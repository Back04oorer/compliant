"""Physical board definitions; all lengths use millimetres."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BoardConfig:
    columns: int = 11
    rows: int = 8
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: str = "DICT_5X5_100"
    legacy: bool = True
    marker_ids: tuple[int, ...] | None = None
    reference_id: str | None = None
    reference_sha256: str | None = None
    nominal_square_mm: float | None = None

    def __post_init__(self):
        if (
            type(self.columns) is not int
            or type(self.rows) is not int
            or self.columns < 3
            or self.rows < 3
        ):
            raise ValueError("A ChArUco board needs at least 3 rows and 3 columns of squares.")
        if not (
            math.isfinite(self.square_mm)
            and math.isfinite(self.marker_mm)
            and 0 < self.marker_mm < self.square_mm
        ):
            raise ValueError("Marker length must be positive and smaller than the square length.")
        if not self.dictionary.startswith("DICT_") or not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"Unknown ArUco dictionary: {self.dictionary}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        if self.columns * self.rows // 2 > len(dictionary.bytesList):
            raise ValueError("The dictionary does not contain enough markers for this board.")
        if self.nominal_square_mm is not None and (
            not math.isfinite(self.nominal_square_mm) or self.nominal_square_mm <= 0
        ):
            raise ValueError("Nominal square length must be positive and finite.")
        if self.marker_ids is not None:
            ids = tuple(self.marker_ids)
            count = self.columns * self.rows // 2
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
            if (
                len(ids) != count
                or len(set(ids)) != count
                or any(type(i) is not int or i < 0 or i >= len(dictionary.bytesList) for i in ids)
            ):
                raise ValueError(
                    "Marker IDs must be unique, in the dictionary, and match the board."
                )
            object.__setattr__(self, "marker_ids", ids)

    @lru_cache(maxsize=64)  # noqa: B019 — bounded cache of immutable, hashable board configs
    def create(self):
        """Cached, immutable board geometry; callers must not change its layout."""
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        args = [] if self.marker_ids is None else [np.asarray(self.marker_ids, dtype=np.int32)]
        board = cv2.aruco.CharucoBoard(
            (self.columns, self.rows), self.square_mm, self.marker_mm, dictionary, *args
        )
        board.setLegacyPattern(self.legacy)
        return board

    def geometry(self):
        board = self.create()
        markers = {
            int(i): np.asarray(p, dtype=np.float32)
            for i, p in zip(board.getIds().reshape(-1), board.getObjPoints())
        }
        return board, board.getChessboardCorners(), markers

    def to_dict(self):
        result = asdict(self)
        if self.marker_ids is None:
            result.pop("marker_ids")  # Keep existing session definitions byte-compatible.
        else:
            result["marker_ids"] = list(self.marker_ids)
        for key in ("reference_id", "reference_sha256", "nominal_square_mm"):
            if result[key] is None:
                result.pop(key)
        return result


PRESETS = {
    "existing-20mm": BoardConfig(),
    "a4-30mm": BoardConfig(columns=8, rows=6, square_mm=30.0, marker_mm=22.5),
}

BOARD_DATA = Path(__file__).parent / "data" / "a4-7x5-38"
DEFAULT_PRESET = "a4-38mm"


def load_board(path):
    """Read a plain BoardConfig JSON or an autograsp.charuco_board.v1 manifest."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    value = json.loads(raw)
    config = dict(value.get("board", value))
    config.update(
        reference_id=value.get("id", path.name), reference_sha256=hashlib.sha256(raw).hexdigest()
    )
    config.setdefault("nominal_square_mm", config["square_mm"])
    return BoardConfig(**config)


PRESETS[DEFAULT_PRESET] = load_board(BOARD_DATA / "board.json")
DEFAULT_BOARD = PRESETS[DEFAULT_PRESET]
LENS_MODELS = ("fisheye", "pinhole", "rational")
# MJPG is the fast default. Uncompressed YUYV avoids JPEG block artefacts at a lower
# frame rate (5 FPS at 2560x720 on the tested USB stereo camera).
PIXEL_FORMATS = ("MJPG", "YUYV")


@dataclass(frozen=True)
class CameraConfig:
    device: int | str = 0
    width: int = 2560
    height: int = 720
    fps: int = 30
    swap: bool = False
    lens_model: str = "fisheye"
    # Sessions saved before this field existed were captured as MJPEG.
    pixel_format: str = "MJPG"

    def __post_init__(self):
        if self.lens_model not in LENS_MODELS:
            raise ValueError(f"Unknown lens model: {self.lens_model}")
        if self.pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"Unknown pixel format: {self.pixel_format}")
        if self.width < 2 or self.width % 2 or self.height < 1 or self.fps < 1:
            raise ValueError("Side-by-side capture requires an even width and positive height/FPS.")

    @property
    def eye_size(self):
        return self.width // 2, self.height

    def to_dict(self):
        return asdict(self)
