"""One pen mounting, one RGB model, one fixed A4 board, one frozen candidate per run."""

import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .artifacts import load_intrinsic
from .config import DEFAULT_BOARD
from .detection import blurred_eyes
from .mono import CHECK
from .observations import Detector
from .pen_feedback import TOPIC
from .pen_geometry import (
    CORNERS,
    MIN_PIVOTS,
    camera_points,
    check_stationary,
    pivot,
    register,
    score,
    split,
    tip_position,
)
from .pen_robot import Flange, read_window
from .realsense import FPS, SIZE
from .session import atomic_bytes, atomic_json, now

TCP_LIMITS_MM = {"rms_mm": 2.0, "max_mm": 4.0}


def candidates(root, serial):
    """Only offer completed checks for this stream, board, serial and lens family."""
    available = {}
    for path in sorted(root.glob("rgb-*"), reverse=True):
        try:
            source = json.loads((path / "source.json").read_text())
            profile = source["camera"]
            report = json.loads((path / "comparison.json").read_text())
            if (
                profile["serial"] != serial
                or profile["stream"] != "color"
                or profile["image_size"] != list(SIZE)
                or profile["format"] != "bgr8"
                or profile["fps"] != FPS
                or source["board"] != DEFAULT_BOARD.to_dict()
                or source["lens_model"] != "pinhole"
                or not report["complete"]
                or [c["goal"] for c in report["checks"]] != [g.key for g in CHECK]
            ):
                continue
            rms = float(report["rms_px"]["fitted"])
            if not np.isfinite(rms) or rms < 0:
                continue
            file = path / "fit/intrinsics_pinhole.npz"
            fit = load_intrinsic(file, expected_size=SIZE, lens_model="pinhole")
            available[path.name] = (
                fit,
                {
                    "run": path.name,
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "K": fit.K.tolist(),
                    "D": fit.D.ravel().tolist(),
                    "model": fit.lens_model,
                    "checked_rms_px": rms,
                    "camera": profile,
                    "board": source["board"],
                },
            )
        except (OSError, TypeError, ValueError, KeyError, AttributeError, EOFError):
            continue
    return available


def snapshot(source, serial):
    detector = Detector(DEFAULT_BOARD)
    with source(serial) as (info, read):
        for _ in range(12):
            read()  # settle auto exposure
        frames = [read() for _ in range(5)]
    shots = []
    for number, frame in frames:
        ids, xy, quality = detector.observe_eye(frame, detector.detectors[0], full=True)
        if len(ids) >= 12 and not blurred_eyes([quality]):
            shots.append((len(ids), quality["sharpness"], number, frame, ids, xy))
    if not shots:
        raise ValueError("未检测到足够清晰的 A4 板，请移开手臂、避开反光，露出至少 12 个内角点。")
    _, _, number, frame, ids, xy = max(shots, key=lambda s: s[:2])
    return frame, {
        "camera": info,
        "frame": number,
        "ids": ids.tolist(),
        "pixels": xy.tolist(),
        "time": now(),
    }


def targets(photo, model, role):
    ids = split(photo["ids"])[0 if role == "train" else 1]
    by_id = dict(zip(photo["ids"], photo["pixels"]))
    return camera_points(ids, [by_id[i] for i in ids], model)


def summarize_tcp(rows):
    if len(rows) < MIN_PIVOTS:
        return None, ""
    try:
        result = pivot(rows)
    except ValueError as error:
        return None, str(error)
    if not np.isfinite([result["rms_mm"], result["max_mm"]]).all():
        return None, "笔尖求解结果无效，请重新采集。"
    if any(result[k] > limit for k, limit in TCP_LIMITS_MM.items()):
        return result, (
            f"笔尖误差超标。RMS {result['rms_mm']:.2f} mm，最大 {result['max_mm']:.2f} mm。"
            f"标准为 RMS ≤ {TCP_LIMITS_MM['rms_mm']:g} mm，最大 ≤ {TCP_LIMITS_MM['max_mm']:g} mm。"
        )
    return result, ""


def add_touch(data, record):
    phase = data["phase"]
    rows = data[phase]
    prior = data["pivot"] + data["train"] + data["check"]
    if prior:
        if record["first_stamp"] <= prior[-1]["last_stamp"]:
            raise ValueError("关节反馈重复或时间倒序，请重新采集。")
        if abs(record["gripper_mm"] - prior[0]["gripper_mm"]) > 1.5:
            raise ValueError("夹爪开度变化超过 1.5 mm。检查笔是否移位，重新夹笔后需要重做 TCP。")
    if phase == "pivot":
        rot = np.array(record["T_base_flange_mm"])[:3, :3]
        for old in rows:
            rel = rot.T @ np.array(old["T_base_flange_mm"])[:3, :3]
            if np.trace(rel) > 1 + 2 * np.cos(np.deg2rad(5)):
                raise ValueError("与已记录的姿态太接近，请保持笔尖位置并改变手腕朝向。")
    else:
        ids = data[phase + "_points"]["ids"]
        i = ids[len(rows)]
        tip = tip_position(record, data["tcp"]["tip_flange_mm"])
        record.update(id=i, tip_base_mm=tip.tolist())
        if phase == "train" and rows:
            actual = np.linalg.norm(tip - [p["tip_base_mm"] for p in rows], axis=1)
            nominal = np.linalg.norm(CORNERS[i] - CORNERS[ids[: len(rows)]], axis=1)
            if np.max(np.abs(actual - nominal)) > 8:
                raise ValueError(
                    "与已采点间距不符，请核对当前和先前的目标位置，检查笔和板是否滑动。"
                )
    rows.append(record)


def freeze(data):
    group = data["train_points"]
    matrix = register(group["camera_mm"], [r["tip_base_mm"] for r in data["train"]])
    fit = score(group, data["train"], matrix)
    if fit["rms_mm"] > 4 or fit["max_mm"] > 8:
        raise ValueError("拟合误差过大，请检查角点对应、笔尖和板面，撤销重采或开始新一轮。")
    data["fit"] = fit
    data["T_base_camera_mm"] = matrix.tolist()
    data["phase"] = "verify_photo"


def result(data):
    matrix = np.array(data["T_base_camera_mm"])
    matrix[:3, 3] /= 1000  # match existing NERO T_base_camera convention
    return {
        "schema": "nero.pen_handeye.v1",
        "created": now(),
        "mode": "eye_to_hand",
        "camera_frame": "realsense_color_optical_frame",
        "robot_frame": "base_link",
        "arm": "right",
        "flange_frame": "flange_link",
        "convention": "T_parent_child maps child into parent. T_base_camera and T_camera_base translations in meters. Fields ending in _mm in millimeters.",
        "T_base_camera": matrix.tolist(),
        "T_camera_base": np.linalg.inv(matrix).tolist(),
        "T_base_camera_mm": data["T_base_camera_mm"],
        "tcp": data["tcp"],
        "intrinsics": data["intrinsics"],
        "urdf_sha256": data["urdf_sha256"],
        "fit": data["fit"],
        "validation": data["validation"],
        "scope": "Held-out pen contacts on this plane only. Not depth or absolute robot accuracy.",
        "applied": False,
    }


class PenController:
    """Serialized with the RGB dashboard. No sampling until an explicit button press."""

    def __init__(self, serial, output, source, reader=read_window, robot_factory=Flange):
        self.serial = serial
        self.rgb_dir = Path(output).resolve()
        self.source, self.reader, self.robot_factory = source, reader, robot_factory
        self.data = {"phase": "idle"}
        self.revision = uuid4().hex
        self.model = self.robot = self.path = None
        self.offer_resume = True

    def pending(self, choices):
        """Only the most recent unfinished pivot, bound to its exact saved contents."""
        if not self.offer_resume:
            return None
        root = self.rgb_dir.parent / "top_pen"
        try:
            file = max(
                root.glob("pen-*/session.json"), key=lambda p: p.stat().st_mtime_ns, default=None
            )
            if file is None or file.is_symlink() or file.parent.is_symlink():
                return None
            raw = file.read_bytes()
            d = json.loads(raw)
            if (
                d["phase"] != "pivot"
                or not d["pivot"]
                or d["train"]
                or d["check"]
                or not isinstance(d["corrections"], list)
                or d["photos"]
                or "tcp" in d
                or (file.parent / "result.json").exists()
                or d["topic"] != TOPIC
                or choices[d["intrinsics"]["run"]][1] != d["intrinsics"]
                or d["urdf_sha256"] != self.robot_factory().sha256
            ):
                return None
            # Replay acquisition checks without reading hardware or trusting a saved fit.
            replay = {"phase": "pivot", "pivot": [], "train": [], "check": []}
            for row in d["pivot"]:
                matrix = np.asarray(row["T_base_flange_mm"])
                measures = [row["first_stamp"], row["last_stamp"], row["gripper_mm"]]
                if (
                    matrix.shape != (4, 4)
                    or not np.isfinite(matrix).all()
                    or not np.isfinite(measures).all()
                    or row["first_stamp"] >= row["last_stamp"]
                ):
                    return None
                add_touch(replay, row)
            return d, {
                "name": file.parent.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "count": len(d["pivot"]),
                "run": d["intrinsics"]["run"],
            }
        except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError):
            return None

    def state(self):
        d = self.data
        phase = d["phase"]
        if phase == "idle":
            choices = candidates(self.rgb_dir, self.serial)
            pending = self.pending(choices)
            return {
                "phase": phase,
                "revision": self.revision,
                "serial": self.serial,
                "choices": [v[1] for v in choices.values()],
                "resume": pending[1] if pending else None,
            }
        tcp, issue = summarize_tcp(d["pivot"]) if phase == "pivot" else (d.get("tcp"), "")
        role = "check" if "check_points" in d else "train"
        ids = d.get(role + "_points", {}).get("ids", [])
        count = len(d[role])
        target = ids[count] if phase in ("train", "check") and count < len(ids) else None
        return {
            "phase": phase,
            "revision": self.revision,
            "serial": self.serial,
            "directory": str(self.path),
            "intrinsics": d["intrinsics"],
            "pivot": len(d["pivot"]),
            "min_pivot": MIN_PIVOTS,
            "tcp": tcp,
            "issue": issue,
            "can_accept_tcp_error": phase == "pivot" and bool(tcp and issue),
            "train": len(d["train"]),
            "check": len(d["check"]),
            "train_ids": d.get("train_points", {}).get("ids", []),
            "check_ids": d.get("check_points", {}).get("ids", []),
            "target": target,
            "role": role,
            "photo": d.get(role + "_photo"),
            "fit": d.get("fit"),
            "validation": d.get("validation"),
            "drift": d.get("drift"),
        }

    def start(self, name, *, resume=None):
        choices = candidates(self.rgb_dir, self.serial)
        choice = choices.get(name)
        if not choice:
            raise ValueError("请选择同一台相机已完成 10 张验证的 640 × 480 彩色内参。")
        model, provenance = choice
        robot = self.robot_factory()
        previous = None
        if resume is not None:
            previous = self.pending(choices)
            if not previous or previous[1]["sha256"] != resume or previous[1]["run"] != name:
                raise ValueError("原始记录或内参已变化，请刷新后重新选择。")
        # Check the actual subscription, not just ROS installation, before recording.
        probe = robot.measure(self.reader())
        if previous and abs(probe["gripper_mm"] - previous[0]["pivot"][0]["gripper_mm"]) > 1.5:
            raise ValueError("夹爪开度已变化，请重新标定笔尖。")
        path = (
            self.rgb_dir.parent
            / "top_pen"
            / f"pen-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        )
        path.mkdir(parents=True, exist_ok=False)
        data = {
            "phase": "pivot",
            "created": now(),
            "intrinsics": provenance,
            "urdf_sha256": robot.sha256,
            "topic": TOPIC,
            "pivot": [],
            "train": [],
            "check": [],
            "corrections": [],
            "photos": [],
        }
        if previous:
            saved, source = previous
            data.update(pivot=saved["pivot"], corrections=saved["corrections"], resumed_from=source)
        atomic_json(path / "session.json", data)
        self.offer_resume = False
        self.model, self.robot, self.path, self.data = model, robot, path, data

    def take_photo(self, d):
        phase = d["phase"]
        role = {"board": "train", "train": "train", "verify_photo": "check", "final": "end"}[phase]
        frame, photo = snapshot(self.source, self.serial)
        previous = d["intrinsics"]["camera"]
        if any(
            photo["camera"][k] != previous[k]
            for k in (
                "serial",
                "stream",
                "format",
                "image_size",
                "fps",
                "K",
                "coeffs",
                "distortion",
            )
        ):
            raise ValueError("相机流或 SDK 参数与标定记录不一致。")
        photo["file"] = f"{role}-{uuid4().hex[:8]}.png"
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise OSError("保存原图失败。")
        atomic_bytes(self.path / photo["file"], png.tobytes())
        d["photos"].append(photo)
        if role != "train":
            d["drift"] = check_stationary(d["train_photo"], photo)
            photo["drift"] = d["drift"]
            if d["drift"]["moved"]:
                d["phase"] = "invalid"
                return
        if role == "end":
            d["validation"] = score(d["check_points"], d["check"], np.array(d["T_base_camera_mm"]))
            d["phase"] = "done"
        else:
            d[role + "_points"] = targets(photo, self.model, role)
            d[role + "_photo"] = photo
            d["phase"] = role

    def advance(self, d, action):
        phase = d["phase"]
        if action == "photo" and (
            phase in ("board", "verify_photo", "final") or (phase == "train" and not d["train"])
        ):
            self.take_photo(d)
        elif action == "record" and phase in ("pivot", "train", "check"):
            tcp = d.get("tcp", {}).get("tip_flange_mm")
            record = self.robot.measure(self.reader(), tcp)
            record["time"] = now()
            add_touch(d, record)
            if phase != "pivot" and len(d[phase]) == len(d[phase + "_points"]["ids"]):
                d["phase"] = "review" if phase == "train" else "final"
        elif action == "undo" and phase in ("pivot", "train", "review", "check", "final"):
            role = {"review": "train", "final": "check"}.get(phase, phase)
            if not d[role]:
                raise ValueError("当前阶段尚无记录。")
            d["corrections"].append({"role": role, "sample": d[role].pop(), "time": now()})
            d["phase"] = role
        elif action in ("confirm", "accept_tcp_error") and phase == "pivot":
            tcp, issue = summarize_tcp(d["pivot"])
            if not tcp or (issue and action == "confirm"):
                raise ValueError(issue or "请先采够 6 个姿态。")
            if action == "accept_tcp_error":
                if not issue:
                    raise ValueError("当前误差符合标准，请使用「确认 TCP」。")
                tcp["accepted_warning"] = {
                    "time": now(),
                    "message": issue,
                    "limits": TCP_LIMITS_MM.copy(),
                    "pose_count": len(d["pivot"]),
                }
            d.update(tcp=tcp, phase="board")
        elif action == "confirm" and phase == "review":
            freeze(d)
        else:
            raise ValueError("当前阶段不可执行此操作。")

    def command(self, action, revision, run=None, *, resume=None):
        if action == "state":
            return self.state()
        if revision != self.revision:
            raise ValueError("另一个页面已操作或服务已重启，请刷新查看进度。")
        if action == "reset":
            self.offer_resume = False
            self.data = {"phase": "idle"}
            self.path = self.robot = self.model = None
        elif action == "start" and self.data["phase"] == "idle":
            self.start(run)
        elif action == "resume" and resume and self.data["phase"] == "idle":
            self.start(run, resume=resume)
        else:
            d = copy.deepcopy(self.data)
            self.advance(d, action)
            atomic_json(self.path / "session.json", d)
            if d["phase"] == "done":
                atomic_json(self.path / "result.json", result(d))
            self.data = d
        self.revision = uuid4().hex
        return self.state()
