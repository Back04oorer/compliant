"""r10 session adapter. Tested with the in-memory MuJoCo bridge only."""

import numpy as np

from .produce_probe import OUT, VIEW, Probe
from .produce_recovery import CENTER, HALF, PICK, supported
from .produce_recovery_real import LiveRecovery, LiveSession


class MeasuredProbe(LiveRecovery, Probe):
    def choose(self, name, stage, view=None):
        action = super().choose(name, stage, view)
        if stage == VIEW and action == PICK:
            self.current = view
        return action

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        def log(op, **data):
            if op == "target":
                data.update(
                    joint_sample=self.sample_stamp,
                    decision_stage=self.stages[-1] if self.stages else None,
                    tip_z=self.tip_z,
                )
            if op == "hold" and data.get("reason", "").startswith("r9 暂停"):
                data["reason"] = "r10 暂停 " + self.status
            return rpc(op, **data)

        return super().execute(lock, read, log, frame_time, stop, pace=pace)


class ProbeSession(LiveSession):
    def __init__(self):
        super().__init__()
        actor = MeasuredProbe.trained()
        actor.trim = self.actor.trim
        actor.peak = 0.0
        self.actor = actor
        with np.load(OUT / "policy.npz") as data:
            self.weights = dict(data)
        self.reason = "START"
        self.blocker = "等待相机"

    def observe(self, view, stamp, now, state):
        if not self.after < stamp or not 0 <= now - stamp <= 0.20:
            self.frames.reset()
            self.pause("STALE")
            self.blocker = "等待新画面"
            return None
        if self.auto and now - self.after > 1.5:
            self.pause("TIMEOUT")
        if not view.labels:
            self.pause("EMPTY")
        if any("EDGE" in s for s in view.labels.values()):
            self.pause("EDGE")
        if max(map(abs, state.qd)) > 0.1:
            self.quiet = 0
        elif state.joint_stamp > self.last_sample:
            self.quiet += 1
        self.last_sample = state.joint_stamp
        if self.quiet < 2:
            self.blocker = "等待机械臂停稳"
            self.frames.reset()
            return None
        self.frames.update(view, stamp, now)

        # completed() discarded the old poses. An ID is only a name, and can
        # recur after three new stable poses, including after a failed throw.
        lock = self.frames.latest
        self.blocker = "" if lock is not None else explain(view, self.frames)
        return lock


def explain(view, frames):
    """Display the limiting measurement. Never grant a lock from this text."""
    if not view.labels:
        return "未检测到目标，停稳隔离后再补料"
    for n, label in sorted(view.labels.items()):
        uid = f"{n}-{view.count[n]}"
        if "EDGE" in label:
            return uid + " 轮廓贴边"
        pose = view.poses.get(n)
        if "FP 3D" not in label or pose is None or not np.isfinite(pose).all():
            return uid + " 等待有效 FP 3D"
        xy = pose[:2, 3]
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        if np.any(abs(xy - CENTER) > HALF + 1.0e-8):
            return uid + " 中心超出范围"
        if not supported(xy, yaw):
            angle = abs((np.degrees(yaw) + 90) % 180 - 90)
            return f"{uid} 偏航 {angle:.1f}° 超限，需 ≤22.9°"
        if not np.isfinite(view.models.support[n]):
            return uid + " 高度无效"
    for n in view.labels:
        track = frames.tracker.tracks.get(n)
        hits = track.hits if track is not None and not track.misses else 0
        if hits < 3:
            return f"{n}-{view.count[n]} 等待稳定 {hits}/3"
    return "物体间距不足" if len(view.labels) > 1 else "等待新观测"
