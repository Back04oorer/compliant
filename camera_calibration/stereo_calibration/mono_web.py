"""Local, explicitly started RGB capture. No frame collection without a live client."""

import asyncio
import base64
import threading
import time
import webbrowser
from contextlib import ExitStack, asynccontextmanager
from typing import Literal

import cv2
import uvicorn
from fastapi import Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .mono import MonoSession
from .pen import PenController
from .realsense import open_color
from .web import STATIC, local_app


class PenRequest(BaseModel):
    revision: str
    run: str | None = None
    resume: str | None = None


class RGBController:
    def __init__(self, serial, output, source):
        self.serial = serial
        self.output = output
        self.source = source
        self.camera = ExitStack()
        self.lock = threading.Lock()
        self.read = self.session = None
        self.preview_owner = None
        self.last = 0.0

    def close(self):
        self.read = None
        if self.session and not self.preview_owner:
            self.session.set_running(False)
        self.preview_owner = None
        self.camera.close()

    def release_if_idle(self):
        with self.lock:
            timeout = 6 if self.preview_owner else 45
            if self.read and time.monotonic() - self.last > timeout:
                self.close()

    def command(self, action, preview=None):
        with self.lock:
            # A pen tab may only view frames. It must never start a collection,
            # feed another tab's RGB fit, or close somebody else's stream.
            if preview and action not in ("open", "frame", "close"):
                raise ValueError("笔尖预览仅支持查看画面。")
            if self.read and self.preview_owner != preview:
                raise ValueError("其他页面正在使用相机，请先在该页关闭预览。")
            picture = None
            try:
                if action == "open" and not self.read:
                    info, self.read = self.camera.enter_context(self.source(self.serial))
                    self.preview_owner = preview
                    if not preview:
                        self.session = MonoSession(self.output, info)
                elif action == "close":
                    self.close()
                elif self.read and action in ("start", "pause"):
                    self.session.set_running(action == "start")
                elif self.read and action == "frame":
                    number, image = self.read()
                    if not preview:
                        image = self.session.process(number, image, time.monotonic())
                    picture = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
                    if not preview and self.session.complete:
                        self.close()
                self.last = time.monotonic()
                if preview:
                    return {"connected": bool(self.read), "image": picture, "pen_preview": True}
                status = self.session.state() if self.session else {}
                return dict(status, serial=self.serial, connected=bool(self.read), image=picture)
            except Exception:
                self.close()
                raise


def create_rgb_app(serial, output, port, source=open_color, *, pen=None):
    controller = RGBController(serial, output, source)
    pen = pen or PenController(serial, output, source)

    async def watch():
        while True:
            await asyncio.sleep(5)
            await asyncio.to_thread(controller.release_if_idle)

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(watch())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(controller.close)

    app = local_app("RealSense RGB", "realsense.html", port, lifespan)

    @app.get("/pen")
    def pen_page():
        return FileResponse(STATIC / "pen.html")

    @app.get("/api/pen/image/{filename}")
    def pen_image(filename: str):
        with controller.lock:
            if not any(p["file"] == filename for p in pen.data.get("photos", [])):
                raise HTTPException(404, "当前记录中无此图像。")
            return FileResponse(pen.path / filename)

    @app.post("/api/pen/{action}")
    def pen_command(
        action: Literal[
            "state",
            "start",
            "resume",
            "record",
            "confirm",
            "accept_tcp_error",
            "photo",
            "undo",
            "reset",
        ],
        request: PenRequest,
    ):
        with controller.lock:
            if controller.read and action in ("photo", "start", "resume"):
                raise HTTPException(409, "请先在 RGB 内参页点击「结束并释放相机」。")
            try:
                return pen.command(action, request.revision, request.run, resume=request.resume)
            except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as error:
                raise HTTPException(409, str(error)) from error

    @app.post("/api/rgb/{action}")
    def command(
        action: Literal["state", "open", "start", "pause", "close", "frame"],
        x_pen_preview: str | None = Header(None, min_length=1, max_length=64),
    ):
        try:
            return controller.command(action, x_pen_preview)
        except ImportError as error:
            raise HTTPException(503, "缺少 RealSense SDK，请用 --extra realsense 启动。") from error
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            raise HTTPException(409, str(error)) from error

    return app


def serve(serial, output, port, no_browser):
    url = f"http://127.0.0.1:{port}"
    print(f"RealSense RGB · {serial} · {url} · Ctrl+C to close", flush=True)
    if not no_browser:
        opener = threading.Timer(1.0, webbrowser.open, args=(url,))
        opener.daemon = True
        opener.start()
    uvicorn.run(
        create_rgb_app(serial, output, port), host="127.0.0.1", port=port, log_level="warning"
    )
