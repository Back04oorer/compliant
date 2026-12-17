"""Offline NERO side toss. Eight direct 100 Hz actions, no path or IK."""

from pathlib import Path

import numpy as np

from .produce_direct import TORQUE
from .produce_rhythm import CENTER, HALF
from .produce_side_limits import MANUAL, SPEED
from .produce_uplift import Uplift

OUT = Path("outputs/produce_side")
POSITION_RESERVE = 0.05  # rad inside the tighter manual/URDF interval
# Conservative *simulation* budgets from the pre-existing reward normalizers.
# The machine's current/thermal and calibrated torque limits are not known.
BUDGET = TORQUE.copy()
NAMES = ("banana", "carrot", "lemon")
CLOCK = np.arange(88)
CENTERS = np.arange(3, 76, 8)
BASIS = np.exp(-0.5 * ((CLOCK[:, None] - CENTERS) / 4.2) ** 2)
BASIS /= np.maximum(1.0, BASIS.sum(1, keepdims=True))
SCALE = np.array([0.85, 0.7, 0.76, 0.74, 0.5, 0.55, 0.52, 1.0])


def initial():
    # Initial mean for the correlated Gaussian output head. Joint velocities
    # are signed fractions of the PD lead, not joint position waypoints.
    theta = np.zeros((3, len(CENTERS), 8))
    theta[:, :, 0] = [0.01, 0.02, 0.04, 0.15, 0.65, 1.18, 1.0, 0.25, 0, 0]
    theta[:, :, 1] = [-0.16, -0.54, -0.55, -0.38, -0.23, -0.08, 0, 0, 0, 0]
    theta[:, :, 2] = [0, 0, -0.02, 0.06, 0.28, 0.63, 0.6, 0.12, 0, 0]
    theta[:, :, 3] = [0, -0.23, -0.20, 0, 0, -0.14, -0.25, 0, 0, 0]
    theta[:, :, 7] = [-0.8, -0.8, -0.8, -0.8, -0.8, -0.6, 1.3, 1.5, 1.5, 1.5]
    return theta


class Side(Uplift):
    def __init__(self, theta=None):
        super().__init__()
        self.limits = np.stack(
            [
                np.maximum(self.limits[0], MANUAL[0]),
                np.minimum(self.limits[1], MANUAL[1]),
            ]
        )
        self.theta = initial() if theta is None else theta

    @classmethod
    def trained(cls, path=OUT / "selected.npz"):
        with np.load(path) as file:
            return cls(file["theta"])

    @property
    def feedback(self):
        return self.theta.shape[1] > len(CENTERS)

    def pick_params(self, name):
        p = super().pick_params(name)
        if self.feedback:
            correction = self.theta[NAMES.index(name), len(CENTERS)]
            p[:2] = np.asarray(p[:2]) + 0.012 * np.tanh(correction[:2])
        return p

    def execute(self, *args, **kwargs):
        raise RuntimeError("simulation only")

    def pd_target(self, phase, q, gap):
        # Limit the command lead on *all* phases, including a transfer from hold.
        pos, v = self.d.qpos[self.pos], self.d.qvel[self.vel]
        if phase == "close":
            # Reduce the PD lead approaching the calibrated tabletop. The
            # lowest fingertip is below the grasp-centre site, especially at roll.
            scale = np.clip((self.d.site_xpos[self.tip, 2] - 0.018) / 0.005, 0.0, 1.0)
            q = pos + scale * (q - pos)
        request = self.kp * (q - pos) - self.kd * v
        budget = BUDGET * (0.71 if self.feedback else 0.82)
        if phase == "swing":
            # A reversal at the wrist can add braking load over the feedback delay.
            budget[6] = 0.55 * BUDGET[6]
        effort = np.clip(request, -budget, budget)
        lead = effort / self.kd + v
        cap = SPEED * (0.8 if phase == "swing" else 0.74)
        lead = np.clip(lead, -cap, cap)
        # Cut outward lead before the hard stop. If inertia carries a joint
        # into the reserve, allow braking and inward motion without a step.
        reserve = POSITION_RESERVE
        if phase != "swing":
            reserve = 0.01 + (POSITION_RESERVE - 0.01) * np.minimum(abs(v) / 1.25, 1.0)
        lower = np.minimum(pos, self.limits[0] + reserve)
        upper = np.maximum(pos, self.limits[1] - reserve)
        return np.clip(pos + lead * self.kd / self.kp, lower, upper)

    def motion_steps(self, name):
        actor = self.theta[NAMES.index(name)]
        if self.feedback:
            correction = actor[len(CENTERS)]
        adaptive = len(actor) == len(CENTERS) + 3

        def adjust(q):
            # The height feature is forward kinematics from the encoders.
            # PPO learns the seven signed corrections, without an IK solver.
            height = self.d.site_xpos[self.tip, 2]
            delta = actor[-2]
            ref = 0.028 if name == "lemon" else 0.0195
            excess = np.clip((height - ref - 0.002 * np.tanh(delta[7])) / 0.009, 0, 1)
            return q + excess * 0.28 * np.tanh(delta[:7]) * self.kd / self.kp

        widths = []
        for tick, (phase, q, gap) in enumerate(super().motion_steps(name)):
            if phase == "swing":
                break
            if phase == "approach" and tick >= 45:
                # At low speed a residual smaller than static friction can
                # stall at the edge. Leave the original settling test intact.
                error = np.linalg.norm(self.d.site_xpos[self.tip] - self.high)
                if 0.0059 < error < 0.016:
                    slow = np.clip(
                        1 - np.max(abs(self.d.qvel[self.vel])) / 0.35, 0.0, 1.0
                    )
                    bound = 2.3 * self.m.dof_frictionloss[self.vel] / self.kp
                    q = q + np.clip(
                        5 * slow * (q - self.d.qpos[self.pos]), -bound, bound
                    )
            if phase == "close":
                widths.append(-np.diff(self.d.qpos[self.fingers]).item())
                if adaptive and len(widths) >= 22:
                    q = adjust(q)
            yield phase, q, gap
            if len(widths) == 28:
                break
        head = BASIS @ actor[: len(CENTERS)]
        if self.feedback:
            # Use only encoder aperture, never oracle contacts or object size.
            # Continue closing while the fingers are still travelling freely.
            tolerance = 0.0004 * np.exp(np.clip(correction[2], -1, 1))
            anchor = self.d.qpos[self.pos].copy()
            for _ in range(21):
                width = -np.diff(self.d.qpos[self.fingers]).item()
                if widths[-4] - width < tolerance:
                    break
                widths.append(width)
                yield (
                    "close",
                    adjust(self.d.qpos[self.pos]) if adaptive else anchor,
                    0.018,
                )
            # Condition the output head on the measured grasp and the pickup
            # location, to correct for the changing direction of joint motion.
            x, y = (self.locked[0][:2] - CENTER) / HALF
            head[:, 7] += 0.28 * np.tanh(correction[3])
            head[:, 1] += 0.12 * (x * correction[4] + y * correction[5])
            head[:, 3] += 0.16 * (x * correction[6] + y * correction[7])
            if adaptive:
                typical = (0.036, 0.031, 0.054)[NAMES.index(name)]
                width = -np.diff(self.d.qpos[self.fingers]).item()
                grip = np.clip((width - typical) / 0.010, -1.0, 1.0)
                head += 0.34 * grip * np.tanh(actor[-1])
        opened = 0
        for i, mean in enumerate(head):
            pos = self.d.qpos[self.pos]
            v = self.d.qvel[self.vel]
            # Learned velocity and aperture actions with bounded proprioceptive
            # feedback; the simulator never supplies the true prop pose here.
            drive = np.tanh(mean[:7]) * 0.80 * SPEED
            if self.feedback and opened > 10:
                drive *= max(0.0, (26 - opened) / 16)
            cmd = pos + (drive + 0.09 * (drive - v)) * self.kd / self.kp
            width = -np.diff(self.d.qpos[self.fingers]).item()
            if opened or mean[7] >= 0:
                opened += 1
                gap = 0.084
            else:
                gap = float(np.clip(width + 0.011 * mean[7], 0.018, 0.083))
            yield "swing", cmd, gap
            if opened >= 34:
                break
        if opened < 34:
            raise RuntimeError("incomplete_release")
        self.timing = {"open_tick": i + 1 - opened, "flow_ticks": i + 1}
