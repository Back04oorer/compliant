"""HTTP input contracts; domain validation remains in config and model modules."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictInt

from .config import DEFAULT_BOARD


class BoardSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    columns: StrictInt = DEFAULT_BOARD.columns
    rows: StrictInt = DEFAULT_BOARD.rows
    square_mm: float = DEFAULT_BOARD.square_mm
    marker_mm: float = DEFAULT_BOARD.marker_mm
    dictionary: str = DEFAULT_BOARD.dictionary
    legacy: bool = DEFAULT_BOARD.legacy
    marker_ids: list[StrictInt] | None = None
    reference_id: str | None = None
    reference_sha256: str | None = None
    nominal_square_mm: float | None = None


class CameraSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: int | str = 0
    width: int = 2560
    height: int = 720
    fps: int = 30
    swap: bool = False
    lens_model: Literal["fisheye", "pinhole", "rational"] = "fisheye"
    pixel_format: Literal["MJPG", "YUYV"] = "MJPG"


class SetupRequest(BaseModel):
    board: BoardSettings
    camera: CameraSettings
    workspace_id: str


class ControlRequest(BaseModel):
    action: Literal[
        "start",
        "pause",
        "resume",
        "undo",
        "fit",
        "reconnect",
        "stop_inspection",
        "stream_only",
        "resume_detection",
        "diagnostic_start",
        "surface_full",
    ]
    workspace_id: str


class TakeOverRequest(BaseModel):
    pids: list[StrictInt]
    workspace_id: str


class SessionRequest(BaseModel):
    path: str | None = None
    replay: bool = False
    workspace_id: str


class FolderRequest(BaseModel):
    kind: Literal["session", "sessions", "diagnostics", "logs"]
    path: str | None = None
    workspace_id: str
