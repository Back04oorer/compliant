"""R12 PPO residual on the R11 per-tick policy. No trajectory generator."""

from pathlib import Path

import numpy as np

from scripts.produce_wrist.policy import CENTER, HALF, NAMES, Network, Wrist
from sim.piper_fast_grasp.produce_probe import Probe
from sim.piper_fast_grasp.produce_side import SPEED
from sim.piper_fast_grasp.produce_side_limits import check_speed

OUT = Path("outputs/produce_smooth")
DIM = 12
REACH = ("approach", "transfer", "descend", "close")


def context(name, pose, transfer):
    x, y, yaw = pose
    return np.array(
        [
            1.0,
            *(0.30 * ((np.array([x, y]) - CENTER) / HALF)),
            0.28 * np.sin(2 * yaw),
            0.28 * np.cos(2 * yaw),
            0.24 * (2 * int(transfer) - 1),
            *(0.18 * (np.arange(3) == NAMES.index(name))),
        ],
        dtype=np.float32,
    )


def expand(action):
    """Inputs for the seven joint channels, shared within base and wrist groups."""
    return np.tanh(action.reshape(-1, 2))[:, [0, 0, 0, 0, 1, 1, 1]]


class Smooth:
    action = None
    coef = None
    diagnostics = False

    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.prev_phase = None
        self.prev_drive = np.zeros(7)
        self.prev_delta = np.zeros(7)
        self.guard_peak = 0.0
        self.raw_peak = 0.0
        self.history = []
        action = self.action
        if self.coef is not None:
            xyz, yaw = selection.track.xyza()
            action = (
                context(selection.name, [*xyz[:2], yaw], self.resume is not None)
                @ self.coef
            )
        self.params12 = None if action is None else expand(action)

    def velocity_input(self, current, previous):
        # Keep independent raw and unmodified r11 estimator channels for validation.
        reference = super().velocity_input(current, previous)
        self.raw_peak = max(self.raw_peak, np.max(np.abs(current) / SPEED))
        self.guard_peak = max(self.guard_peak, np.max(np.abs(reference) / SPEED))
        if not self.diagnostics:
            check_speed(current, "原始反馈")
            check_speed(reference, "独立外推")
        if self.params12 is None or self.prev_phase not in REACH:
            return reference
        z = self.params12
        delta = current - previous
        # Alternating residuals are less informative than sustained acceleration.
        change = np.abs(delta - self.prev_delta)
        self.prev_delta = delta
        gain = (0.42 + 0.38 * z[0]) / (1.0 + (2.6 + 2.4 * z[1]) * change)
        estimate = current + np.clip(gain * delta, -0.6, 0.6)
        # Preserve the original high-speed attenuation rule.
        return np.where(
            (abs(current) > 3.6) & (abs(estimate) < abs(current)), current, estimate
        )

    def pd_target(self, phase, q, gap):
        pos = self.d.qpos[self.pos]
        if self.params12 is not None and phase in REACH:
            z = self.params12
            drive = (q - pos) * self.kp / self.kd
            # Residual is computed before the existing effort, speed, position
            # and table constraints. No effect on jaw commands or the swing head.
            descending = phase in ("descend", "close")
            strength = 0.30 + 0.25 * z[3 if descending else 2]
            if phase == "descend" and self.prev_phase != phase:
                strength = 0.58 + 0.32 * z[4]
            scale = 1.0 + 0.085 * z[5]
            if len(z) == 8 and not descending:
                v = self.d.qvel[self.vel]
                drive = drive + z[7] * (0.14 * drive + 0.06 * (drive - v))
            if len(z) == 11 and phase != "close":
                # Continuous observation feature for dynamic feedback. At each
                # height PPO can choose both drive and braking, with either sign.
                h = self.d.site_xpos[self.tip, 2]
                high = h * h / (h * h + 0.080**2)
                v = self.d.qvel[self.vel]
                drive = drive * (1 + 0.21 * high * z[7] + 0.06 * (1 - high) * z[8]) + (
                    0.10 * high * z[9] + 0.05 * (1 - high) * z[10]
                ) * (drive - v)
            if len(z) == 9:
                # Let PPO separately anticipate delayed braking and the time
                # to contact. No changes to press/lift/reopen decisions.
                if descending:
                    scale = 1.0 + 0.13 * z[6]
                    if phase == "close":
                        strength = 0.18 + 0.16 * z[7]
                else:
                    v = self.d.qvel[self.vel]
                    drive = drive + 0.18 * z[8] * (drive - v)
            if len(z) == 10:
                v = self.d.qvel[self.vel]
                if descending:
                    scale = 1.0 + 0.09 * z[7]
                else:
                    drive = drive + 0.14 * z[8] * (drive - v)
                if phase == "close":
                    strength = 0.18 + 0.15 * z[9]
            delta = drive * scale - self.prev_drive
            request = self.prev_drive + (1.0 - strength) * delta
            if len(z) in (7, 8, 10, 11) and not descending:
                # Additional headroom for approaching from the last held pose.
                # This restricts the PD request, never the measured velocity.
                reserve = (0.617 + 0.024 * z[6, :3]) * SPEED[:3]
                request[:3] = np.clip(request[:3], -reserve, reserve)
            q = pos + request * self.kd / self.kp
        target = super().pd_target(phase, q, gap)
        self.prev_drive = (target - pos) * self.kp / self.kd
        self.prev_phase = phase
        return target


class Actor(Smooth, Wrist, Probe):
    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            coef = data["coef"]
            if (
                coef.shape
                not in ((9, DIM), (9, 14), (9, 16), (9, 18), (9, 20), (9, 22))
                or not np.isfinite(coef).all()
            ):
                raise ValueError("invalid r12 coefficients")
        actor = cls.trained()
        actor.select = Network(path)
        actor.coef = coef
        return actor
