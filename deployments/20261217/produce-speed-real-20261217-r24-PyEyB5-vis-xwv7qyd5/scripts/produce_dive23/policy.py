"""First descent feedback, before r22 actuator filtering and safety limits."""

import numpy as np

from scripts.produce_directness.policy import Directness
from scripts.produce_wrist.policy import NAMES

PARENT = Directness.motion_steps
SHAPE = (8, 7)


def features(name, xy, yaw):
    x, y = xy
    return np.asarray(
        [
            1.0,
            *(0.8 * (np.arange(3) == NAMES.index(name))),
            0.23 * (x + 0.405) / 0.15,
            0.23 * y / 0.16,
            0.23 * np.cos(2 * yaw),
            0.23 * np.sin(2 * yaw),
        ],
        np.float32,
    )


def correct(a, phase, q, gap, z):
    if a.retarget or phase not in ("descend", "close"):
        return q, gap
    h = a.tip_z
    # Smoothly remove the arm correction near the prop. The inherited
    # finger-clearance controller and measured-height squeeze stay in charge.
    clear = np.clip((h - 0.075) / 0.046, 0.0, 1.0)
    clear = clear * clear * (3.0 - 2.0 * clear)
    if clear:
        pos = a.d.qpos[a.pos]
        v = a.d.qvel[a.vel]
        drive = (q - pos) * a.kp / a.kd
        change = (0.34 * z[0] + 0.18 * z[1] * np.tanh((h - 0.116) / 0.028)) * drive
        change += 0.16 * z[2] * (drive - v)
        change[4:] += 0.18 * z[3] * drive[4:]
        q = q + clear * change * a.kd / a.kp
    if gap > 0.018:
        # Only bias free travel. Never advance the full-close request.
        s = 1.0 / (1.0 + (h / 0.112) ** 6)
        gap = float(
            np.clip(gap - s * (0.010 * z[4] + 0.004 * z[5] * (2 * s - 1)), 0.019, 0.084)
        )
    return q, gap


def wrap(matrix, action=None):
    def steps(a, name):
        z = None
        for phase, q, gap in PARENT(a, name):
            if z is None:
                xyz, yaw = a.locked
                x = features(name, xyz[:2], yaw)
                z = np.tanh(x @ matrix if action is None else action)
            q, gap = correct(a, phase, q, gap, z)
            yield phase, q, gap

    return steps
