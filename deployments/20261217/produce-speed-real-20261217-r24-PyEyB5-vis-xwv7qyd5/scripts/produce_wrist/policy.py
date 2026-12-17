"""r11 simulation only. A new learned absolute wrist action ahead of the r10 motor policy."""

from pathlib import Path

import numpy as np

from sim.piper_fast_grasp.produce_probe import Probe
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF, NAMES

OUT = Path("outputs/produce_wrist")
ANGLES = np.deg2rad(np.arange(-100, 101, 5))


def features(xy, yaw, fruit):
    return np.array(
        [
            *((np.array(xy) - CENTER) / HALF),
            np.cos(yaw),
            np.sin(yaw),
            np.cos(2 * yaw),
            np.sin(2 * yaw),
            *(float(n == fruit) for n in NAMES),
        ],
        np.float32,
    )


def candidates(x, angles=ANGLES):
    """Pose observations in the world and in each possible gripper frame."""
    x = np.atleast_2d(x)
    a = np.broadcast_to(angles, (len(x), len(angles)))
    u, v, c, s, cc, ss = x[:, :6].T[:, :, None]
    cosine = cc * np.cos(2 * a) + ss * np.sin(2 * a)
    sine = ss * np.cos(2 * a) - cc * np.sin(2 * a)
    return np.concatenate(
        (
            np.broadcast_to(x[:, None, :], (*a.shape, 9)),
            np.stack(
                [
                    a,
                    a * a,
                    u * a,
                    v * a,
                    c * np.cos(a) + s * np.sin(a),
                    s * np.cos(a) - c * np.sin(a),
                    cosine,
                    sine,
                    np.exp(4 * (cosine - 1)),
                    np.exp(15 * (cosine - 1)),
                ],
                axis=2,
            ),
        ),
        axis=2,
    ).astype(np.float32)


class Network:
    def __init__(self, path):
        with np.load(path) as f:
            self.w = dict(f)

    def __call__(self, obs):
        h = candidates(obs)[0]
        for i in range(3):
            h = h @ self.w[f"w{i}"] + self.w[f"b{i}"]
            if i < 2:
                h = np.tanh(h)
        index = int(np.argmax(h[:, 0]))
        action = np.r_[ANGLES[index], np.tanh(h[index, 1:])]
        if "margin" in self.w:
            return augment(action, margin_input(obs, action) @ self.w["margin"])
        if "residual" in self.w:
            return augment(action, residual_input(obs, action) @ self.w["residual"])
        return action


def residual_input(obs, action):
    x, y, c, s, cc, ss, b, k, l = obs
    angle = action[0]
    return np.array(
        [
            1,
            x,
            y,
            x * x,
            y * y,
            x * y,
            c,
            s,
            cc,
            ss,
            b,
            k,
            l,
            angle,
            angle**2,
            x * angle,
            y * angle,
            x * cc,
            x * ss,
            y * cc,
            x * b,
            x * k,
            x * l,
            x**3,
            x**4,
            x * x * cc,
        ],
        np.float32,
    )


def augment(action, raw):
    d = np.tanh(raw)
    return np.r_[action[0] + 0.28 * d[0], action[1:], d[1:]]


def margin_input(obs, action):
    """Polynomial features let PPO localise corrections to high reach demands."""
    x, y = obs[:2]
    return residual_input(obs, action) * (0.04 + 0.9 * x**4 + 0.06 * y**4)


class Wrist:
    # In the simulator, the new network chooses the absolute rotation seen by
    # all learned seven-axis motor heads. Object offsets stay in the mesh frame.
    def above(self, name):
        super().above(name)
        xyz, yaw = self.locked
        self.choice = self.select(features(xyz[:2], yaw, name))
        self.angle = float(self.choice[0])
        if len(self.choice) > 4:
            self.high[:2] += self.choice[7:9] * [0.045, 0.025]

    def pick_params(self, name):
        p = super().pick_params(name)
        p[:3] = np.array(p[:3]) + self.choice[1:4] * [0.012, 0.009, 0.004]
        if len(self.choice) > 4:
            # Express the learned base-frame correction in the mesh coordinates
            # expected by the frozen grasp policy.
            c, s = np.cos(self.locked[1]), np.sin(self.locked[1])
            p[:2] = np.array(p[:2]) + np.array([[c, s], [-s, c]]) @ (
                self.choice[4:6] * [0.042, 0.026]
            )
            p[2] += 0.008 * self.choice[6]
        return p


class TrainingActor(Wrist, Probe):
    pass
