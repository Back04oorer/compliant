"""r18. Encoder feedback for approach and a short post-release return."""

from pathlib import Path

import mujoco as mj
import numpy as np

OUT = Path("outputs/produce_efficiency")
DIM = 15
EXTRA = 27


class Efficient:
    weights18 = action18 = None

    def begin(self, lock, seed):
        super().begin(lock, seed)
        self.z18 = None
        self.j18 = np.empty((3, self.m.nv))
        self.start18 = None

    def reach_commands(self, name, phase):
        if self.start18 is None:
            p = self.d.site_xpos[self.tip]
            xy = self.locked[0][:2] - p[:2]
            self.start18 = np.array(
                [1, *np.clip(xy / 0.35, -1, 1), np.clip((p[2] - 0.30) / 0.20, -1, 1)],
                np.float32,
            )
            raw = self.action18
            if self.weights18 is not None:
                raw = self.start18 @ self.weights18
            if raw is not None:
                self.z18 = np.tanh(np.asarray(raw, float))
        yield from super().reach_commands(name, phase)

    def motion_steps(self, name):
        yield from super().motion_steps(name)
        if self.z18 is not None and self.status == "swing" and self.age17 == 34:
            for _ in range(EXTRA):
                yield "swing", self.d.qpos[self.pos].copy(), 0.084

    def pd_target(self, phase, q, gap):
        z = self.z18
        approach = phase in ("transfer", "approach") and not self.retarget
        returning = phase == "swing" and gap >= 0.084 and self.age17 >= 21
        if z is not None and (approach or returning):
            pos = self.d.qpos[self.pos]
            mj.mj_jacSite(self.m, self.d, self.j18, None, self.tip)
            J = self.j18[:, self.vel]
            if approach:
                # Signed cross-track speed and joint lag from live encoders.
                e = self.locked[0][:3] - self.d.site_xpos[self.tip]
                e = e / (np.linalg.norm(e) + 1e-6)
                drive = (q - pos) * self.kp / self.kd
                v = self.d.qvel[self.vel]
                speed = J @ v
                cross = speed - e * (e @ speed)
                gain = np.tanh(
                    np.linalg.norm(self.high - self.d.site_xpos[self.tip]) / 0.096
                )
                delta = gain * (
                    J.T @ (2.9 * z[:3] * cross + 1.8 * z[3] * e)
                    + 0.23 * z[4] * drive
                    + 0.43 * z[5] * (drive - v)
                )
                delta[4:] += gain * (
                    0.18 * z[6] * drive[4:] + 0.28 * z[7] * (drive[4:] - v[4:])
                )
            else:
                # Independent signed gains per drive. The sensitivity to +Y
                # changes with wrist pose. No home target or IK waypoints.
                t = min(1.0, (self.age17 - 21) / (34 + EXTRA - 21 - 7))
                pulse = np.sin(np.pi * t) ** 2
                axis = J[1] + 0.35 * J[0] - 0.30 * J[2]
                delta = (
                    pulse * (0.94 + 0.72 * z[8:]) * axis / (np.linalg.norm(axis) + 1e-6)
                )
            q = q + delta * self.kd / self.kp
        return super().pd_target(phase, q, gap)
