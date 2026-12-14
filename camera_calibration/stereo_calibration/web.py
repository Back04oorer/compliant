"""Local HTTP interface. Camera and workflow ownership remain in the controller."""

import base64
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import DEFAULT_PRESET, PRESETS, BoardConfig
from .devices import discover_cameras
from .schemas import (
    BoardSettings,
    ControlRequest,
    FolderRequest,
    SessionRequest,
    SetupRequest,
    TakeOverRequest,
)
from .workspace import Workspace

STATIC = Path(__file__).parent / "static"


@lru_cache(maxsize=64)
def capture_thumbnail(path):
    # Original captures are immutable. Decode at reduced size, off the camera thread.
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise HTTPException(404, "Saved image not found")
    height, width = image.shape[:2]
    image = cv2.resize(image, (512, max(1, round(height * 512 / width))))
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def local_app(title, page, port, lifespan):
    app = FastAPI(title=title, lifespan=lifespan, docs_url=None, redoc_url=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{host}" for host in hosts}

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        if request.headers.get("host") not in hosts or (
            request.headers.get("origin") and request.headers["origin"] not in origins
        ):
            return JSONResponse(
                {"detail": "This app accepts local, same-origin requests only."}, status_code=403
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / page)

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    return app


def create_app(controller, port=8765):
    workspace = (
        controller
        if isinstance(controller, Workspace)
        else Workspace(output=controller.output, controller=controller)
    )

    @asynccontextmanager
    async def lifespan(_app):
        workspace.start()
        try:
            yield
        finally:
            workspace.close()

    app = local_app("Stereo calibration", "index.html", port, lifespan)

    @app.get("/api/state")
    def state():
        return workspace.state()

    @app.get("/api/sessions")
    def sessions():
        return workspace.sessions()

    @app.get("/api/folders")
    def folders():
        return workspace.folders()

    @app.post("/api/folders/open")
    def open_folder(selection: FolderRequest):
        try:
            return workspace.open_folder(
                selection.kind, path=selection.path, revision=selection.workspace_id
            )
        except (ValueError, OSError) as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/sessions/open")
    def open_session(selection: SessionRequest):
        if selection.replay and not selection.path:
            raise HTTPException(422, "Select a saved session to replay.")
        try:
            return workspace.switch(
                path=selection.path, replay=selection.replay, revision=selection.workspace_id
            )
        except (ValueError, OSError, TimeoutError, KeyError, TypeError) as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/setup")
    def setup():
        return {"presets": {k: v.to_dict() for k, v in PRESETS.items()},
                "default_preset": DEFAULT_PRESET, "devices": discover_cameras()}

    @app.get("/api/cameras")
    def cameras():
        return {"devices": discover_cameras()}

    @app.post("/api/configure")
    def configure(settings: SetupRequest):
        try:
            return workspace.command(
                "configure", settings.model_dump(), revision=settings.workspace_id
            )
        except (ValueError, OSError, TimeoutError) as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/control")
    def control(command: ControlRequest):
        try:
            return workspace.command(command.action, revision=command.workspace_id)
        except (ValueError, OSError, TimeoutError) as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/camera/holders")
    def holders(workspace_id: str):
        try:
            return workspace.camera_holders(revision=workspace_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/camera/take-over")
    def take_over(request: TakeOverRequest):
        try:
            return workspace.take_over_camera(request.pids, revision=request.workspace_id)
        except (ValueError, OSError, TimeoutError) as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/frame.jpg")
    def frame(frame_id: int, workspace_id: str, mode: Literal["raw", "rectified"] = "raw"):
        try:
            image = workspace.image(frame_id, mode, revision=workspace_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if image is None:
            raise HTTPException(404, "This frame is no longer available.")
        return Response(image, media_type="image/jpeg", headers={"X-Frame-Id": str(frame_id)})

    @app.get("/api/live.jpg")
    def live_frame(workspace_id: str, mode: Literal["raw", "rectified"] = "raw", after: int = -1):
        try:
            frame = workspace.live_image(mode, after, revision=workspace_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if frame is None:
            return Response(status_code=204)
        sequence, image, age, timestamp = frame
        return Response(
            image,
            media_type="image/jpeg",
            headers={
                "X-Frame-Id": str(sequence),
                "X-Frame-Age-Ms": f"{age * 1000:.1f}",
                "X-Frame-Timestamp-Monotonic": repr(timestamp),
            },
        )

    @app.get("/api/live.png")
    def native_frame(workspace_id: str, after: int = -1):
        """Lossless native pixels for diagnostics, in original camera stream order."""
        try:
            packet = workspace.native_frame(after, revision=workspace_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if packet is None:
            return Response(status_code=204)
        ok, encoded = cv2.imencode(".png", packet.image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(500, "Cannot encode the camera frame.")
        return Response(encoded.tobytes(), media_type="image/png", headers={
            "X-Frame-Id": str(packet.sequence),
            "X-Frame-Timestamp-Monotonic": repr(packet.timestamp),
            "X-Workspace-Id": workspace_id,
            "X-Image-Order": "camera-stream",
        })

    @app.get("/api/board.png")
    def board(preset: str | None = None, pattern_only: bool = False):
        if preset is not None and preset not in PRESETS:
            raise HTTPException(404, "Unknown board preset")
        config = PRESETS[preset] if preset else workspace.board
        margin = 0 if pattern_only else 20
        image = config.create().generateImage(
            (config.columns * 60 + margin * 2, config.rows * 60 + margin * 2), marginSize=margin
        )
        return Response(cv2.imencode(".png", image)[1].tobytes(), media_type="image/png")

    @app.get("/api/captures/{capture_id}")
    def saved_capture(capture_id: str, thumbnail: bool = True):
        with workspace.access() as active:
            session = active.session if active else None
            if session is None or capture_id not in {
                view["id"] for view in active.state()["saved_views"]
            }:
                raise HTTPException(404, "Capture not found")
            path = session.path / "frames" / f"{capture_id}.png"
        if thumbnail:
            return Response(capture_thumbnail(path), media_type="image/jpeg")
        return FileResponse(path, media_type="image/png", filename=path.name)

    @app.get("/api/board.pdf")
    def printable_board(preset: str = DEFAULT_PRESET):
        from .boards import pdf

        if preset not in PRESETS:
            raise HTTPException(404, "Unknown board preset")
        return Response(
            pdf(PRESETS[preset]),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="charuco-{preset}.pdf"'},
        )

    @app.post("/api/boards/inspect")
    def inspect_board(settings: BoardSettings):
        try:
            config = BoardConfig(**settings.model_dump())
            image = config.create().generateImage(
                (config.columns * 60 + 40, config.rows * 60 + 40), marginSize=20)
            encoded = base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")
            return {"board": config.to_dict(), "preview": f"data:image/png;base64,{encoded}"}
        except (ValueError, cv2.error) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/board.pdf")
    def custom_printable_board(settings: BoardSettings):
        from .boards import pdf
        try:
            document = pdf(BoardConfig(**settings.model_dump()))
        except (ValueError, cv2.error) as error:
            raise HTTPException(422, str(error)) from error
        return Response(document, media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="charuco-board.pdf"'})

    @app.get("/api/artifacts/{candidate}/{filename}")
    def artifact(candidate: str, filename: str):
        allowed = {
            "stereo_params.npz",
            "stereo_params.yaml",
            "report.json",
            "candidate.json",
            "left_fisheye.npz",
            "right_fisheye.npz",
            "left_pinhole.npz", "right_pinhole.npz",
            "left_rational.npz", "right_rational.npz",
            "physical_report.json",
        }
        with workspace.access() as active:
            session = active.session if active else None
            if (
                session is None
                or filename not in allowed
                or candidate not in {c["id"] for c in session.data["candidates"]}
            ):
                raise HTTPException(404, "Artifact not found")
            path = session.path / "results" / candidate / filename
        if not path.is_file():
            raise HTTPException(404, "Artifact has not been generated yet")
        return FileResponse(path, filename=filename)

    return app
