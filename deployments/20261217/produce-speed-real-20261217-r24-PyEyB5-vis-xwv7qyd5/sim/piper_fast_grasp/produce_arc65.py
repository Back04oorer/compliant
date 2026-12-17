"""Low arc towards -Y. Reuse the measured-state pick policy and r6 action limits."""

from pathlib import Path
from typing import ClassVar

import numpy as np

from .produce_rhythm import CENTER, HALF
from .produce_side import NAMES, SPEED, Side
from .produce_side import OUT as R6

OUT = Path("outputs/produce_arc65")
# Fractions of the per-axis manual velocity limits for the swing.
CAP = np.array([0.615, 0.72, 0.65, 0.72, 0.68, 0.67, 0.65]) * SPEED
PREOPEN = {"banana": 0.066, "carrot": 0.060, "lemon": 0.078}


def prior():
    with np.load(R6 / "selected.npz") as f:
        w = f["theta"].copy()
    # Initial PPO distribution. Reduce the reverse sweep and late reversals.
    w[:, :4, 0] *= 0.47
    w[:, :4, 2] *= 0.7
    w[:, :3, 1:7] *= 0.76
    w[:, 7:10, :7] *= 0.6
    w[:, 4:7, 1] -= 0.42
    w[:, 4:7, 3] += 0.17
    return w


class Arc65(Side):
    checkpoint = "arc_best.npz"
    preopen: ClassVar[dict[str, float]] = PREOPEN
    swing_cap = CAP

    @classmethod
    def trained(cls, path=None):
        return super().trained(path or OUT / cls.checkpoint)

    def reach_commands(self, name, phase):
        # Both reach and descent are feedback actions. Switch observations on
        # approach instead of commanding an intermediate stationary posture.
        for prompt, q, gap in super().reach_commands(name, phase):
            yield prompt, q, min(gap, self.preopen[name])
            delta = self.d.site_xpos[self.tip] - self.high
            if (
                np.linalg.norm(delta) < 0.018
                and np.max(abs(self.d.qvel[self.vel])) < 1.20
            ):
                return

    def motion_steps(self, name):
        self.previous_drive = None
        descent = 0
        for phase, q, gap in super().motion_steps(name):
            if phase == "descend":
                descent += 1
                # Close the free space earlier, keeping room for the prop.
                gap = min(
                    gap,
                    max(
                        self.preopen[name] - 0.015,
                        self.preopen[name] - 0.00145 * descent,
                    ),
                )
            yield phase, q, gap

    def pd_target(self, phase, q, gap):
        pos = self.d.qpos[self.pos]
        drive = (q - pos) * self.kp / self.kd
        if phase == "swing":
            drive = np.clip(drive, -self.swing_cap, self.swing_cap)
            speed = self.d.qvel[self.vel]
            toward = drive * speed > 0
            gain = np.clip((0.82 - abs(speed) / SPEED) / 0.19, 0.0, 1.0)
            drive = np.where(toward, gain * drive, drive)
            drive = self.previous_drive + np.clip(
                (drive - self.previous_drive) * 0.53, -0.36, 0.36
            )
        lead = super().pd_target(phase, pos + drive * self.kd / self.kp, gap)
        self.previous_drive = (lead - pos) * self.kp / self.kd
        return lead


def refinement_prior():
    """Seed an extra XY observation head with the swing from stage one."""
    w = np.load(OUT / "arc_best.npz")["theta"]
    r6 = np.load(R6 / "selected.npz")["theta"]
    w[0, :4] = 0.6 * w[0, :4] + 0.4 * r6[0, :4]
    w[0, 5:7, 1] -= 0.25
    w[1, 1, 1] += 0.6 * (w[1, 0, 1] + 0.05)
    w[1, 0, 1] = -0.05
    w = np.pad(w, ((0, 0), (0, 2), (0, 0)))
    # Steer away from lateral error at the two ends of the mat.
    w[:, 14, 0] = 0.17
    return w


class SmoothArc(Arc65):
    """Condition the swing on the locked object position, before any motion."""

    checkpoint = "flow_best.npz"
    follow: ClassVar[dict[str, tuple[int, float]]] = {
        "banana": (2, 0.65),
        "carrot": (5, 0.42),
        "lemon": (7, 0.78),
    }

    @property
    def theta(self):
        return self.conditioned

    @theta.setter
    def theta(self, weights):
        self.params = weights
        self.conditioned = weights[:, :13]

    def begin(self, selection, seed):
        self.conditioned = self.params[:, :13].copy()
        super().begin(selection, seed)
        i = NAMES.index(selection.name)
        xy = (self.locked[0][:2] - CENTER) / HALF
        correction = xy @ self.params[i, 13:15]
        self.conditioned[i, 1:4, 0] += correction[0]
        self.conditioned[i, 4:7, 1:] += correction[1:]

    def motion_steps(self, name):
        opened = 0
        start, brake = self.follow[name]
        for phase, q, gap in super().motion_steps(name):
            if phase == "swing" and gap >= 0.084:
                opened += 1
                scale = 1 - brake * np.clip((opened - start) / 7, 0, 1)
                pos = self.d.qpos[self.pos]
                q = pos + scale * (q - pos)
            yield phase, q, gap


def features(xyz, yaw):
    x, y = (xyz[:2] - CENTER) / HALF
    return np.array([1.0, x, y, np.sin(yaw) / 0.4, np.cos(yaw)])


class MatArc(SmoothArc):
    """Wide approach, with a small pose-dependent correction to PPO actions."""

    checkpoint = "mat_best.npz"
    preopen: ClassVar[dict[str, float]] = {
        "banana": 0.084,
        "carrot": 0.078,
        "lemon": 0.08,
    }

    def begin(self, selection, seed):
        super().begin(selection, seed)
        i = NAMES.index(selection.name)
        steer, pitch, scale, wrist = (features(*self.locked) @ self.params[i, 15:])[:4]
        self.conditioned[i, 1:4, 0] += np.clip(steer, -0.43, 0.43)
        self.conditioned[i, 4:7, 1] += np.clip(pitch, -0.32, 0.32)
        self.conditioned[i, 4:7, 3] += np.clip(wrist, -0.31, 0.31)
        self.swing_cap = CAP.copy()
        self.swing_cap[[0, 2]] *= np.clip(0.95 + scale, 0.68, 1.04)


class LowArc(MatArc):
    """Final offline policy. Estimate actuator response during the first 24 swing ticks."""

    checkpoint = "selected.npz"
    follow: ClassVar[dict[str, tuple[int, float]]] = {
        **MatArc.follow,
        "banana": (2, 0.55),
    }

    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.compensation = {"banana": 1.8, "carrot": 2.4, "lemon": 2.4}[selection.name]
        self.response_ref = {"banana": 0.76, "carrot": 0.76, "lemon": 0.755}[
            selection.name
        ]
        self.drive_sum = self.speed_sum = self.sample_count = 0
        self.gain = 1.0

    def pd_target(self, phase, q, gap):
        if phase == "swing":
            pos = self.d.qpos[self.pos]
            if self.sample_count < 24:
                self.speed_sum += np.linalg.norm(self.d.qvel[self.vel][:4])
                self.drive_sum += np.linalg.norm(self.previous_drive[:4])
                self.sample_count += 1
                if self.sample_count == 24:
                    loss = self.response_ref - self.speed_sum / max(
                        0.01, self.drive_sum
                    )
                    self.gain = 1 + np.clip(self.compensation * loss, 0, 0.21)
                    self.swing_cap = np.minimum(
                        self.swing_cap * self.gain, 0.72 * SPEED
                    )
            q = pos + self.gain * (q - pos)
            # Reduce the downward shoulder action at the low edge of the mat.
            h = self.d.site_xpos[self.tip, 2]
            q[1] -= (
                0.62 * np.clip((0.0183 - h) / 0.002, 0.0, 1.0) * self.kd[1] / self.kp[1]
            )
        return super().pd_target(phase, q, gap)
