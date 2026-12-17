"""Offline lift-and-observe PPO. No ROS, hardware, or camera imports."""

from pathlib import Path

import numpy as np

from .produce_arc65 import LowArc
from .produce_direct import Direct
from .produce_recovery import (
    LIFT,
    NAMES,
    OPEN,
    PAUSE,
    PICK,
    PRESS,
    SWING,
    Policy,
    Recovery,
    supported,
)
from .produce_refeed import APPROACH, CLOSE_Z

OUT = Path("outputs/produce_probe")
CLOSING, CARRY, CLEAR, VIEW = range(4)
# Option availability depends only on where in the motion the actor is.
# No grasp estimate, load threshold or object truth selects OPEN or PICK.
ACTIONS = ((PRESS, LIFT, PAUSE), (SWING, OPEN, PAUSE), (LIFT, PAUSE), (PICK, PAUSE))
MASKS = np.array([[i in options for i in range(6)] for options in ACTIONS])
OBS = 30
PROFILES = ((0.55, 10), (0.60, 9), (0.65, 9), (0.70, 8), (0.76, 8), (0.82, 7))


class Probe(Recovery):
    lift_ticks = 7
    brake_ticks = 4

    def configure(self, *args, **kwargs):
        super().configure(*args, **kwargs)
        self.stages = []
        self.probes = []
        self.reference = None
        self.scan_start = 0
        self.drive = None
        if "drive_w1" in self.policy.weights:
            self.drive = Policy(
                {
                    k[6:]: v
                    for k, v in self.policy.weights.items()
                    if k.startswith("drive_")
                },
                getattr(self.policy, "drive_rng", None),
            )

    def features(self, name, stage, view=None):
        w, e = map(np.array, zip(*self.grip_history))
        z = self.tip_z
        reference = (
            self.reference if self.reference is not None else (z, w[-1], e.mean())
        )
        delta = (
            np.zeros(2) if view is None else view.track.pose[:2, 3] - self.locked[0][:2]
        )
        x = np.array(
            [
                *(name == n for n in NAMES),
                *(stage == i for i in range(4)),
                (w[-1] - 0.04) / 0.02,
                (self.width - 0.04) / 0.02,
                (w[-1] - self.width) / 0.004,
                (w[-1] - w[0]) / 0.003,
                np.ptp(w) / 0.001,
                np.std(w) / 0.0005,
                e.mean(),
                e.min(),
                e.max(),
                e[-1] - e[0],
                np.std(e),
                (z - CLOSE_Z[name]) / 0.02,
                (z - reference[0]) / 0.02,
                (w[-1] - reference[1]) / 0.003,
                e.mean() - reference[2],
                np.max(abs(self.d.qvel[self.vel])),
                (self.ticks - self.scan_start) / 60.0,
                self.ticks / 500.0,
                *(delta / 0.07),
                np.linalg.norm(delta) / 0.04,
                (reference[1] - 0.04) / 0.02,
                reference[2],
            ],
            dtype=np.float32,
        )
        return np.clip(x, -3, 3)

    def choose(self, name, stage, view=None):
        self.stages.append(stage)
        self.tick_decisions.append(self.ticks)
        return self.policy.choose(self.features(name, stage, view), MASKS[stage])

    def test_lift(self, name):
        # Reuse the 100 Hz seven-joint policy with fingers kept closed.
        scale, ticks = 1.0, self.lift_ticks
        if self.drive is not None:
            xyz, yaw = self.locked
            x = np.array(
                [
                    *(name == n for n in NAMES),
                    (xyz[0] + 0.41) / 0.15,
                    (xyz[1] + 0.015) / 0.15,
                    np.cos(yaw),
                    np.sin(yaw),
                    self.tip_z / 0.03,
                    self.aperture / 0.04,
                ],
                dtype=np.float32,
            )
            scale, ticks = PROFILES[self.drive.choose(x, np.ones(6, dtype=bool))]
        for i in range(ticks):
            q, _ = Direct.act(self, name, "lift", i, self.high, self.angle)
            pos = self.d.qpos[self.pos]
            yield "probe", pos + scale * (q - pos), 0.018
        anchor = self.d.qpos[self.pos].copy()
        for _ in range(self.brake_ticks):
            yield "probe", anchor, 0.018

    def motion_steps(self, name):
        while self.ticks < 900:
            self.reference = None
            gap = APPROACH[name]
            z = min(CLOSE_Z[name] + self.extra_z, CLOSE_Z[name] + 0.001)
            close = 0
            stream = LowArc.motion_steps(self, name)
            for phase, q, _ in stream:
                if phase == "close":
                    close += 1
                    if self.tip_z <= z:
                        gap = 0.018
                    if close == 28:
                        break
                yield phase, q, gap
            anchor = self.d.qpos[self.pos].copy()
            self.scan_start = self.ticks
            while self.ticks < 900:
                choice = self.choose(name, CLOSING)
                if choice == LIFT:
                    break
                if choice != PRESS:
                    self.stop("pause")
                    return
                for _ in range(9):
                    yield "close", anchor, 0.018 if self.tip_z <= z else gap
            else:
                break
            # Preserve the independent r9 pre-swing check at the table. Its
            # result is never passed into the actor or used to trigger a retry.
            permit = self.release_permitted(name)
            self.reference = (
                self.tip_z,
                self.aperture,
                np.mean([e for _, e in self.grip_history]),
            )
            yield from self.test_lift(name)
            choice = self.choose(name, CARRY)
            self.probes.append(
                (self.ticks, self.tip_z - self.reference[0], choice, bool(permit))
            )
            if choice == SWING:
                if not permit:
                    self.stop("veto")
                    return
                before = self.aperture
                for phase, q, gap in stream:
                    if phase != "close":
                        yield phase, q, gap
                if self.aperture - before < 0.006:
                    self.stop("release")
                    return
                self.status = "swing"
                self.timing.update(outcome="swing")
                return
            if choice != OPEN:
                self.stop("pause")
                return
            anchor = self.d.qpos[self.pos].copy()
            for _ in range(75):
                if self.aperture >= 0.071:
                    break
                yield "reopen", anchor, 0.084
            if self.choose(name, CLEAR) != LIFT:
                self.stop("pause")
                return
            yield from self.reach_commands(name, "approach")
            park = self.d.qpos[self.pos].copy()
            for _ in range(36):
                yield "settle", park, 0.084
                if np.max(abs(self.d.qvel[self.vel])) < 0.09 and self.tip_z > 0.13:
                    break
            else:
                self.stop("not_settled")
                return
            self.vision.reset()
            for _ in range(17):
                yield "observe", park, 0.084
            lock = self.vision.lock(name)
            if lock is None or not supported(*self.xy_yaw(lock), self.center):
                self.stop("no_target")
                return
            if self.choose(name, VIEW, lock) != PICK:
                self.stop("pause")
                return
            self.fresh.append(lock.track.pose[:2, 3].tolist())
            self.resume = park
            active = self.steps
            super().begin(lock, [*self.d.ctrl[:7], self.width])
            self.steps = active
        self.stop("expired")
