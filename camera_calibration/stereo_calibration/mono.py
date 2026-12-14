"""Guided single-camera collection and same-frame SDK vs fitted model comparison."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .artifacts import Intrinsics, load_intrinsic
from .config import DEFAULT_BOARD
from .detection import DEFAULT_MIN_CHARUCO_CORNERS, blurred_eyes
from .guidance import (
    PATTERN_GOALS,
    VALIDATION_GOALS,
    Goal,
    Hold,
    achieved,
    describe_points,
    different,
    position_radius,
)
from .lenses import project_points
from .observations import Detector
from .offline import fit_single
from .poses import board_pose
from .session import atomic_bytes, atomic_json, now

# Wide-angle stereo rim and physical plane tests are not RGB intrinsic fit objectives.
TRAIN = PATTERN_GOALS
CHECK = [*VALIDATION_GOALS, Goal("desk", "桌面", "", "desk")]
# Outline corners in printed board order, even when the sheet is held in portrait.
TILTS = {"top": (0, 1), "bottom": (3, 2), "left": (0, 3), "right": (1, 2)}


@dataclass
class View:
    left_ids: np.ndarray
    left_points: np.ndarray
    number: int


def evaluate(view, board, model):
    """Pose per image, intrinsics frozen. Score every observed corner, even large errors."""
    obj = board.create().getChessboardCorners()[view.left_ids]
    try:
        r, t = board_pose(obj, view.left_points, model.K, model.D, lens_model=model.lens_model)
        pred, _ = project_points(obj, r, t, model.K, model.D, lens_model=model.lens_model)
        error = np.linalg.norm(pred.reshape(-1, 2) - view.left_points, axis=1)
        if not np.isfinite(error).all():
            raise ValueError("Non-finite reprojection")
        return {"rms_px": float(np.sqrt(np.mean(error**2))), "max_px": float(error.max())}
    except (ValueError, cv2.error) as exc:
        return {"rms_px": None, "error": str(exc)}


def comparison(checks):
    result = {}
    for name in ("factory", "fitted"):
        values = [v[name]["rms_px"] for v in checks]
        result[name] = None
        if values and None not in values:
            result[name] = float(
                np.sqrt(np.average(np.square(values), weights=[v["corners"] for v in checks]))
            )
    return result


class MonoSession:
    """One directory and one frozen fit per run. Never modify existing candidates."""

    def __init__(self, output, info):
        self.root = Path(output).resolve()
        self.info = info
        self.board = DEFAULT_BOARD
        self.detector = Detector(self.board)
        self.factory = Intrinsics(
            np.array(info["K"]), np.zeros((5, 1)), tuple(info["image_size"]), "pinhole"
        )
        self.hold = Hold(eyes=("left",))
        self.path = self.fitted = self.reference = self.previous = None
        self.train, self.checks = [], []
        self.running = False
        self.progress = 0.0
        self.message = "让标定板面向相机，点击开始采集。"
        self.corners = 0

    @property
    def complete(self):
        return len(self.checks) == len(CHECK)

    @property
    def goal(self):
        if self.complete or (not self.fitted and len(self.train) == len(TRAIN)):
            return None
        return CHECK[len(self.checks)] if self.fitted else TRAIN[len(self.train)]

    def set_running(self, value):
        self.hold.reset()
        self.progress = 0.0
        self.running = value and not self.complete
        if value and self.path is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.path = self.root / f"rgb-{stamp}-{uuid4().hex[:8]}"
            self.path.mkdir(parents=True, exist_ok=False)
            (self.path / "train").mkdir()
            (self.path / "check").mkdir()
            atomic_json(
                self.path / "source.json",
                {
                    "created": now(),
                    "camera": self.info,
                    "board": self.board.to_dict(),
                    "opencv": cv2.__version__,
                    "lens_model": "pinhole",
                },
            )

    def state(self):
        return {
            "camera": self.info,
            "directory": str(self.path) if self.path else None,
            "running": self.running,
            "complete": self.complete,
            "message": self.message,
            "desk": bool(self.goal and self.goal.kind == "desk"),
            "corners": self.corners,
            "progress": self.progress,
            "training": len(self.train),
            "training_total": len(TRAIN),
            "checks": len(self.checks),
            "checks_total": len(CHECK),
            "comparison": comparison(self.checks),
            "fit": {
                "K": self.fitted.K.tolist(),
                "D": self.fitted.D.ravel().tolist(),
                "rms_px": self.fitted.rms,
            }
            if self.fitted
            else None,
        }

    def _capture(self, frame, view, signature):
        check = self.fitted is not None
        records = self.checks if check else self.train
        folder = "check" if check else "train"
        filename = f"{folder}/{len(records) + 1:02}-{self.goal.key}.png"
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise OSError("PNG encoding failed")
        atomic_bytes(self.path / filename, png.tobytes())
        record = {
            "goal": self.goal.key,
            "file": filename,
            "frame": view.number,
            "saved": now(),
            "corners": len(view.left_ids),
            "ids": view.left_ids.tolist(),
            "pixels": view.left_points.tolist(),
        }
        if check:
            record.update(
                factory=evaluate(view, self.board, self.factory),
                fitted=evaluate(view, self.board, self.fitted),
            )
        records.append(record)
        self.previous = signature
        if self.reference is None:
            self.reference = signature["scale"]
        self.hold.reset()
        self.progress = 0.0
        if check:
            atomic_json(
                self.path / "comparison.json",
                {
                    "checks": records,
                    "rms_px": comparison(records),
                    "complete": self.complete,
                    "physical_accuracy_verified": False,
                    "scope": "Fresh color reprojection checks only. No depth or robot validation.",
                },
            )
            if not self.complete and self.goal.kind == "desk":
                self.set_running(False)
                self.message = "请把板平放在工作台上，再继续。"
            if self.complete:
                self.running = False
                self.message = "验证已完成。结果仅用于对比，未写入设备。"
        else:
            atomic_json(self.path / "training.json", records)
            if len(records) == len(TRAIN):
                output = self.path / "fit"
                fit_single(self.path / "train", output, self.board, "pinhole")
                self.fitted = load_intrinsic(
                    output / "intrinsics_pinhole.npz",
                    expected_size=self.factory.image_size,
                    lens_model="pinhole",
                )
                self.set_running(False)
                self.message = "拟合完成。换一个角度，点击开始验证。"

    def _hint(self, signature, quality):
        if not signature or signature["pose_layout_rank"] < 2:
            return "请让至少 12 个不共线的内角点出现在画面里。"
        if blurred_eyes([quality]):
            return "角点模糊，请停稳并检查反光。"
        goal = self.goal
        if goal.kind != "desk" and not achieved(signature, self.reference, goals=[goal]):
            if goal.kind == "near":
                return "把板移近镜头，让图案比第一张大约 30%。"
            if goal.kind in TILTS:
                return "把橙线标出的板边抬向镜头，逐渐增大角度或靠近一些。"
            return "移动标定板，让白色十字进入蓝圈。"
        if not different(signature, self.previous):
            return "请改变标定板的位置、距离或倾角。"
        return ""

    def process(self, number, frame, timestamp):
        ids, pixels, quality = self.detector.observe_eye(
            frame, self.detector.detectors[0], full=False
        )
        self.corners = len(ids)
        size = self.factory.image_size
        signature = None
        if len(ids) >= DEFAULT_MIN_CHARUCO_CORNERS:
            signature = describe_points(ids, pixels, size, self.board)
        preview = frame.copy()
        for point in pixels:
            cv2.circle(preview, tuple(np.rint(point).astype(int)), 3, (95, 243, 77), -1)
        if signature:
            centre = tuple(
                np.rint([signature["x"] * size[0], signature["y"] * size[1]]).astype(int)
            )
            if self.goal and self.goal.kind in TILTS:
                a, b = TILTS[self.goal.kind]
                edge = np.rint(np.array(signature["outline"])[[a, b]]).astype(int)
                cv2.line(preview, tuple(edge[0]), tuple(edge[1]), (0, 130, 255), 6)
            cv2.drawMarker(preview, centre, (30, 30, 30), cv2.MARKER_CROSS, 26, 6)
            cv2.drawMarker(preview, centre, (255, 255, 255), cv2.MARKER_CROSS, 24, 3)
        if self.goal and self.goal.target:
            target = tuple(np.rint(np.array(self.goal.target) * size).astype(int))
            cv2.circle(preview, target, round(position_radius(size)), (255, 155, 35), 3)
        if self.complete:
            return preview
        if not self.running:
            if self.fitted is None:
                self.message = "准备好后点击开始采集。" if not self.train else "采集已暂停。"
            else:
                self.message = (
                    "请将板平放到工作台，再开始桌面检查。"
                    if self.goal.kind == "desk"
                    else "请变换倾角或距离，再点击开始验证。"
                )
            return preview
        hint = self._hint(signature, quality)
        if hint:
            self.hold.reset()
            self.progress, self.message = 0.0, hint
            return preview
        desk = self.goal.kind == "desk"
        self.message = "请将板平放在实际工作台上并静置。" if desk else "请保持稳定，自动保存原图。"
        self.progress, best = self.hold.update(
            View(ids, pixels, number), timestamp, frame, [quality], resting=desk
        )
        if best is not None:
            _, raw, chosen, _ = best
            self._capture(
                raw, chosen, describe_points(chosen.left_ids, chosen.left_points, size, self.board)
            )
        return preview
