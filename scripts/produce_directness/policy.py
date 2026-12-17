"""r19 joint feedback and aperture residuals. No next-object pose is assumed."""

from pathlib import Path

import mujoco as mj
import numpy as np

OUT = Path("outputs/produce_directness")
DIM = 16
SCALE = np.array([0.82, 0.55, 0.43, 0.42, 0.22, 0.23, 0.37, 0.25], np.float32)


class Directness:
    weights19 = action19 = None

    def begin(self, lock, seed):
        super().begin(lock, seed)
        self.obs19 = None
        self.delta19 = None
        self.down19 = 0

    def reach_commands(self, name, phase):
        if self.obs19 is None:
            p = self.d.site_xpos[self.tip]
            dx, dy = self.locked[0][:2] - p[:2]
            yaw = self.locked[1]
            self.obs19 = np.array(
                [
                    1.0,
                    np.tanh((0.26 - p[2]) / 0.11),
                    np.tanh(dx / 0.14),
                    np.tanh(dy / 0.24),
                    np.cos(2 * yaw),
                    np.sin(2 * yaw),
                    float(name == "carrot"),
                    float(name == "lemon"),
                ],
                np.float32,
            )
            raw = (
                self.action19 if self.weights19 is None else self.obs19 @ self.weights19
            )
            if raw is not None:
                self.delta19 = np.tanh(np.asarray(raw, float))
                # Recovery remains gated by the original OPEN and fresh PICK.
                if self.reentry is not None:
                    self.reentry = self.reentry.copy()
                    self.reentry[2] += 1.42 * self.delta19[14]
                    self.reentry[3] += 0.40 * self.delta19[15]
        z = self.delta19
        self.down19 = 0
        if z is None or self.retarget:
            yield from super().reach_commands(name, phase)
            return
        saved = self.high.copy()
        try:
            # Modulate the inherited network's input only. The motor output
            # still comes from the 100 Hz actor and the measured joint state.
            self.high += np.array([0.018, 0.025, 0.055]) * z[:3]
            yield from super().reach_commands(name, phase)
        finally:
            self.high[:] = saved

    def motion_steps(self, name):
        for phase, q, gap in super().motion_steps(name):
            if (
                self.delta19 is not None
                and phase in ("descend", "close")
                and gap > 0.018
            ):
                near = 1 / (1 + (self.tip_z / 0.042) ** 6)
                g = self.delta19
                gap = float(
                    np.clip(
                        gap + 0.009 * g[12] * (1 - near) + 0.008 * g[13] * near,
                        0.019,
                        0.084,
                    )
                )
            yield phase, q, gap

    def pd_target(self, phase, q, gap):
        z = self.delta19
        if z is not None and phase in ("transfer", "approach", "descend"):
            pos = self.d.qpos[self.pos]
            v = self.d.qvel[self.vel]
            mj.mj_jacSite(self.m, self.d, self.j18, None, self.tip)
            J = self.j18[:, self.vel]
            drive = (q - pos) * self.kp / self.kd
            if phase == "descend":
                self.down19 += 1
                u = np.exp(-(((self.down19 - 1) / 12.0) ** 2))
                delta = u * (
                    J[:2].T @ (3.0 * z[7:9] * (J[:2] @ v)) + 0.15 * z[9] * drive
                )
                delta[3:] += u * (
                    0.26 * z[10] * drive[3:] + 0.28 * z[11] * (drive[3:] - v[3:])
                )
            else:
                delta = J.T @ (2.4 * z[3:6] * (J @ v)) + 0.18 * z[6] * drive
            q = q + delta * self.kd / self.kp
        return super().pd_target(phase, q, gap)
