"""r22. Causal joint drive smoothing and PPO corrections after the jaw opens."""

import numpy as np

from sim.piper_fast_grasp.produce_side import Side

# Overlapping features of elapsed controller ticks. No Cartesian target or waypoint.
T = np.arange(122)[:, None] * 0.005
BASIS = np.exp(
    -0.5
    * (
        (T - np.array([0.096, 0.153, 0.218, 0.285, 0.37, 0.455]))
        / [0.032, 0.045, 0.053, 0.061, 0.065, 0.05]
    )
    ** 2
)
MASK = np.minimum(
    np.clip((T[:, 0] - 0.075) / 0.03, 0, 1), np.clip((0.545 - T[:, 0]) / 0.085, 0, 1)
)
MASK = MASK**2 * (3 - 2 * MASK)
SHAPE = (8, 6 * 7)
SEPARATE = np.clip((T[:, 0] - 0.120) / 0.035, 0, 1)
SEPARATE = SEPARATE**2 * (3 - 2 * SEPARATE)


def features(pose, fruit):
    x, y, yaw = pose
    return np.asarray(
        [
            1.0,
            0.30 * (x + 0.41) / 0.15,
            0.30 * (y + 0.015) / 0.15,
            0.20 * np.cos(yaw),
            0.20 * np.sin(yaw),
            0.27 * (fruit == "banana"),
            0.27 * (fruit == "carrot"),
            0.27 * (fruit == "lemon"),
        ],
        np.float32,
    )


class Coast:
    def __init__(self, weights=None, action=None, *, delayed=False):
        self.delayed = delayed
        self.weights = weights
        self.action = action
        self.i = 0
        self.filtered = None

    def apply(self, actor, state, command, mid):
        if command is None or command[0] != "swing" or command[2] < 0.084:
            return
        i = self.i
        self.i += 1
        if i == 0:
            self.x = features([*actor.locked[0][:2], actor.locked[1]], actor.fruit17)
            raw = self.x @ self.weights if self.action is None else self.action
            self.z = 0.38 * np.tanh(raw.reshape(6, 7))
        if i >= len(MASK) or not MASK[i]:
            return
        u = actor.last_cmd
        drive = (u[:7] - state.q) * actor.kp / actor.kd
        # Carry forward the measured motion at entry. Integrate only the filtered
        # drive, never positions. Keep the r20 jaw and original drive envelope.
        if self.filtered is None:
            self.filtered = state.qd.copy()
        self.filtered += 0.186 * (drive - self.filtered)
        entry = SEPARATE[i] if self.delayed else 1.0
        if not entry:
            return
        delta = self.filtered - drive + BASIS[i] @ self.z
        request = u[:7] + entry * MASK[i] * delta * actor.kd / actor.kp
        data = actor.d
        if mid:
            actor.d = actor.inner_data
        try:
            u[:7] = Side.pd_target(actor, "swing", request, command[2])
        finally:
            actor.d = data
