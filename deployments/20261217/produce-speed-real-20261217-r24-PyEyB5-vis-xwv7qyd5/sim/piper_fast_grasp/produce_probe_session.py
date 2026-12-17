"""r24 200 Hz session adapter. Tested with the in-memory MuJoCo bridge only."""

import numpy as np

from .produce_probe import OUT, VIEW, Probe
from .produce_recovery import CENTER, HALF, PICK, supported
from .produce_recovery_real import LiveRecovery, LiveSession


from scripts.produce_wrist.policy import Wrist
from scripts.produce_smooth.policy import Smooth
from scripts.produce_separation.runtime import Release
from scripts.produce_efficiency.runtime import Efficient
from scripts.produce_directness.runtime import Directness
from scripts.produce_hz200.runtime import LiveMotor
from scripts.produce_center24.runtime import Center, attach
from scripts.produce_efficiency.planar import usable


class BaseProbe(Smooth, Wrist, LiveRecovery, Probe):
    def choose(self, name, stage, view=None):
        action = super().choose(name, stage, view)
        if stage == VIEW and action == PICK:
            self.current = view
        return action

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        def log(op, **data):
            if op == "target":
                data.update(
                    **self.log20,
                    joint_sample=self.sample_stamp,
                    decision_stage=self.stages[-1] if self.stages else None,
                    tip_z=self.tip_z,
                    wrist_action=self.choice.tolist(),
                    r12_guard_peak=float(self.guard_peak),
                    r12_raw_peak=float(self.raw_peak),
                    r17_open_tick=self.age17,
                    r18_enabled=self.z18 is not None,
                    r19_action=self.delta19.tolist(),
                    r17_decisions=[] if self.log20["r20_mid"] else self.decisions_this_tick(),
                    r17_release_active=bool(0 < self.age17 <= 21 and self.z17 is not None),
                )
            if op == "hold" and data.get("reason", "").startswith("r9 暂停"):
                data["reason"] = "r24 200 Hz 暂停 " + self.status
            return rpc(op, **data)

        return super().execute(lock, read, log, frame_time, stop, pace=pace)


class MeasuredProbe(Center, LiveMotor, Directness, Efficient, Release, BaseProbe):
    pass


from scripts.produce_wrist.supply import Supply


class ProbeSession(Supply, LiveSession):
    def __init__(self):
        super().__init__()
        actor = MeasuredProbe.trained()
        attach(actor)
        actor.trim = self.actor.trim
        actor.peak = 0.0
        self.actor = actor
        with np.load(OUT / "policy.npz") as data:
            self.weights = dict(data)
        self.reason = "START"
        self.blocker = "等待相机"

    @staticmethod
    def describe(view, frames):
        return explain(view, frames)


def explain(view, frames):
    """Display the limiting measurement. Never grant a lock from this text."""
    if not view.labels:
        return "空区等待，禁止伸手"
    for n, label in sorted(view.labels.items()):
        uid = f"{n}-{view.count[n]}"
        if "EDGE" in label:
            return uid + " 轮廓被画面裁切"
        pose = view.poses.get(n)
        if not usable(view,n,label) or pose is None or not np.isfinite(pose).all():
            return uid + " 等待有效 FP 3D 或香蕉桌面定位"
        xy = pose[:2, 3]
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        if not supported(xy, yaw) and np.any(abs(xy - CENTER) > HALF + 1.0e-8):
            return uid + " 中心超出范围"
        if not supported(xy, yaw):
            return uid + " 超出 55 cm 水平半径，请移向框内"
        if not np.isfinite(view.models.support[n]):
            return uid + " 高度无效"
    for n in view.labels:
        track = frames.tracker.tracks.get(n)
        hits = track.hits if track is not None and not track.misses else 0
        if hits < 3:
            return f"{n}-{view.count[n]} 等待稳定 {hits}/3"
    return "物体间距不足" if len(view.labels) > 1 else "等待新观测"
