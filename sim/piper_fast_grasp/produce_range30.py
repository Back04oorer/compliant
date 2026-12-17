"""Radial and wrist corrections to the low-arc PPO. Simulation only."""

from pathlib import Path

import numpy as np

from .produce_arc65 import LowArc
from .produce_side import NAMES

OUT = Path("outputs/produce_recovery")
DIMS = 15


def radial(xy):
    radius = np.linalg.norm(xy)
    near = np.clip((0.31 - radius) / 0.055, 0.0, 1.25)
    far = np.clip((radius - 0.46) / 0.12, 0.0, 1.12)
    return np.array([near, far])


def initial():
    theta = np.zeros((2, len(NAMES), 1, DIMS))
    # Initialize a smaller reach error for the approach network outside
    # its training distribution. The measurement for descent is unchanged.
    theta[1, :, :, 0] = -0.97
    return theta


class Edge:
    edge = None
    trim = None

    def above(self, name):
        super().above(name)
        xy = self.locked[0][:2]
        i = NAMES.index(name)
        near, far = radial(xy)
        z = np.array([near, far]) @ self.edge[:, i, 0, :]
        if self.trim is not None:
            features = np.array(
                [1.0, -xy[1] / 0.165, np.sin(self.angle) / 0.4, np.cos(self.locked[1])]
            )
            z += far**2 * (features @ self.trim[i])
        self.adjustment = z = np.tanh(z)
        self.high[:2] += 0.120 * z[0] * xy / np.linalg.norm(xy)
        self.high[2] += 0.050 * z[1]
        self.extra_z = 0.004 * z[5]

    def begin(self, selection, seed):
        super().begin(selection, seed)
        i = NAMES.index(selection.name)
        z = self.adjustment
        self.conditioned[i, 1:4, :4] += z[6:10] * [0.43, 0.33, 0.30, 0.33]
        self.conditioned[i, 4:7, [1, 3, 7]] += (
            z[10:13, None] * np.array([0.28, 0.28, 0.43])[:, None]
        )
        self.conditioned[i, 4:7, 0] += 0.32 * z[13]
        start, brake = LowArc.follow[selection.name]
        if selection.name == "banana":
            brake = 0.48
        self.follow = {
            **LowArc.follow,
            selection.name: (start, float(np.clip(brake + 0.30 * z[14], 0, 0.95))),
        }

    def pick_params(self, name):
        p = super().pick_params(name)
        yaw = self.locked[1]
        c, s = np.cos(yaw), np.sin(yaw)
        z = self.adjustment
        p[:2] = np.asarray(p[:2]) + np.array([[c, s], [-s, c]]) @ (
            z[2:4] * [0.032, 0.014]
        )
        p[2] += z[4] * 0.009
        return p
