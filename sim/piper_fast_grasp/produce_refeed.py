"""Use the r7 policy with measured-depth closure and an empty-grasp branch."""

from collections import deque

import numpy as np

from .produce_arc65 import LowArc
from .produce_arc65_real import LiveArc

# Grasp-centre site in base coordinates and useful encoder aperture, metres.
CLOSE_Z = {"banana": 0.029, "carrot": 0.027, "lemon": 0.041}
WIDTH = {"banana": (0.023, 0.050), "carrot": (0.019, 0.042), "lemon": (0.035, 0.065)}
OPEN = 0.084
APPROACH = {"banana": 0.071, "carrot": 0.064, "lemon": 0.075}


class Refeed(LowArc):
    """No IK. The PPO still controls the descent, lift, release and transfer."""

    effort = None
    sample_stamp = None

    def __init__(self, theta):
        super().__init__(theta)
        self.follow = {**self.follow, "banana": (2, 0.48)}

    retry = False

    @property
    def aperture(self):
        return float(-np.diff(self.d.qpos[self.fingers]).item())

    @property
    def tip_z(self):
        return float(self.d.site_xpos[self.tip, 2])

    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.timing = {}
        self.failure = None
        self.swinging = False
        self.wide = APPROACH[selection.name] + (0.008 if self.retry else 0.0)
        self.close_z = CLOSE_Z[selection.name]
        self.observed_at = None
        self.grip_samples = deque(maxlen=6)
        self.started_z = None

    def observe_grip(self):
        if self.sample_stamp is not None and self.sample_stamp == self.observed_at:
            return
        self.observed_at = self.sample_stamp
        self.grip_samples.append((self.aperture, self.effort))

    def secure(self, name):
        if len(self.grip_samples) < self.grip_samples.maxlen:
            return False
        lo, hi = WIDTH[name]
        widths, efforts = zip(*self.grip_samples)
        return (
            lo <= min(widths)
            and max(widths) <= hi
            and max(widths) - min(widths) < 0.00075
            and self.aperture - self.width > 0.0012
            and self.tip_z <= CLOSE_Z[name] + 0.001
            and (self.effort is None or max(efforts) < -0.40)
        )

    def clear(self, name, why):
        self.failure = why
        # Release at the pickup height, then lift with the same reach network.
        anchor = self.d.qpos[self.pos].copy()
        for _ in range(98):
            if self.aperture >= 0.067:
                break
            yield "reopen", anchor, OPEN
        else:
            raise RuntimeError("夹爪未重新张开，暂停")
        for phase, q, _ in self.reach_commands(name, "approach"):
            yield phase, q, OPEN
        anchor = self.d.qpos[self.pos].copy()
        for _ in range(25):
            if np.max(abs(self.d.qvel[self.vel])) < 0.09:
                break
            yield "settle", anchor, OPEN
        else:
            raise RuntimeError("抬离后尚未停稳，暂停")
        if self.tip_z < 0.135:
            raise RuntimeError("未抬离抓取区，暂停")
        self.timing = {
            "outcome": "miss",
            "why": why,
            "flow_ticks": 0,
            "open_tick": None,
            "close_z": self.started_z,
        }

    def motion_steps(self, name):
        closed = 0
        heights = deque(maxlen=7)
        for phase, q, gap in super().motion_steps(name):
            if phase in ("approach", "transfer", "settle", "descend"):
                gap = self.wide
            elif phase == "close":
                closed += 1
                if self.started_z is None and self.tip_z <= self.close_z:
                    self.started_z = self.tip_z
                if self.started_z is None:
                    heights.append(self.tip_z)
                    if (
                        closed >= 12
                        and self.tip_z > self.close_z + 0.003
                        and np.ptp(heights) < 0.0015
                    ):
                        yield from self.clear(name, "blocked_high")
                        return
                    gap = self.wide
                else:
                    self.observe_grip()
                    gap = 0.018
            elif phase == "swing" and not self.swinging:
                self.observe_grip()
                if not self.secure(name):
                    yield from self.clear(name, "no_grip")
                    return
                self.swinging = True
                self.grasp_width = self.aperture
            yield phase, q, gap
            if phase == "close" and closed == 27:
                # Let the jaw catch up before r7 samples its width to condition
                # the swing. Do not spend extra ticks pushing down on a prop.
                if self.started_z is None:
                    yield from self.clear(name, "high")
                    return
                anchor = self.d.qpos[self.pos].copy()
                for _ in range(66):
                    self.observe_grip()
                    if self.secure(name) or self.aperture < 0.0188:
                        break
                    yield "close", anchor, 0.018
                if not self.secure(name):
                    yield from self.clear(name, "empty_or_slipping")
                    return
        if self.aperture - self.grasp_width < 0.006:
            raise RuntimeError("未确认松爪，暂停")
        self.timing.update(outcome="swing", close_z=self.started_z)


class LiveRefeed(Refeed, LiveArc):
    def read_checked(self, read):
        state = super().read_checked(read)
        if not np.isfinite(state.effort):
            raise ValueError("夹爪负载反馈无效")
        self.effort = state.effort
        self.sample_stamp = state.joint_stamp
        return state

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        def logged(op, **kw):
            if op == "hold" and kw["reason"] == "随挥完成" and self.failure:
                kw["reason"] = "未挥臂，重新张开并抬离 " + self.failure
            if op == "target":
                kw.update(retry=self.retry, grip_effort=self.effort)
            return rpc(op, **kw)

        return super().execute(lock, read, logged, frame_time, stop, pace=pace)
