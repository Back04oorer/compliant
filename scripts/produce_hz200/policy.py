"""An eight-output 5 ms residual on frozen r19 references. Simulation only."""

import numpy as np

from scripts.produce_rate.control import DualRate
from sim.piper_fast_grasp.produce_side import Side
from sim.piper_fast_grasp.student_trial import jaw_waypoint

from .estimator import features

# Per-axis normalized observations. Share statistical strength between arm drives.
AXES = np.array([0, 0, 0, 1, 1, 1, 1, 2])
FEATURES = 16
SHAPE = (3, FEATURES)


def observed(phase, mid, q, qd, width, ref, prev, prev2, gap, age):
    x = np.empty((8, FEATURES))
    x[:7, 0] = qd * 0.5
    x[:7, 1] = (ref[:7] - q) * 4
    x[:7, 2] = (ref[:7] - prev[:7]) * 46
    x[:7, 3] = (prev[:7] - prev2[:7]) * 46
    x[7, :4] = [
        (gap - width) * 25,
        (ref[7] - width) * 100,
        (ref[7] - prev[7]) * 1250,
        (prev[7] - prev2[7]) * 1250,
    ]
    np.clip(x[:, :4], -2, 2, out=x[:, :4])
    x[:, 4:8] = x[:, :4] * (1 if mid else -1)
    x[:, 8:10] = x[:, :2] * (phase == "swing")
    x[:, 10:12] = x[:, :2] * (phase in ("descend", "close", "probe"))
    x[:, 12:14] = x[:, :2] * np.clip((age - 12) * 0.15, -1.5, 1.5)
    x[:, 14] = x[:, 1] - x[:, 0]
    x[:, 15] = x[:, 2] - x[:, 3]
    return x


class Motor(DualRate):
    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.plant.enable(seed)
        self.prev2 = self.last_cmd.copy()
        self.trace = []
        self.prev_shift = np.zeros(8)
        self.tip_actual = []
        self.actual_samples = []
        self.seed_cmd = self.last_cmd.copy()

    def velocity_input(self, current, previous):
        self.measured = self.plant.read()
        _q, v, _w = self.measured
        t = self.sample_stamp
        self.sample_stamp = t - 0.001 * self.plant.age[self.plant.index]
        try:
            return super().velocity_input(v, previous)
        finally:
            self.sample_stamp = t

    def next_target(self, state):
        state.q, state.width = self.measured[0], self.measured[2]
        i = self.plant.index
        if self.predict_gain:
            prev = self.applied[-2] if i >= 2 else self.seed_cmd
            older = self.applied[-4] if i >= 4 else self.seed_cmd
            # Age relative to the last receipt plus one nominal period.
            age = self.plant.age[i] - self.plant.dt[i - 1] + 5 if i else 12
            z = features(state.q, self.measured[1], prev[:7], older[:7], age)
            state.q = state.q + self.predict_gain * np.einsum(
                "ij,ij->i", z, self.predictor
            )
        old = self.last_cmd
        mid = self.secondary
        link = self.plant
        cmd = super().next_target(state)
        if cmd is None:
            link.stop()
            return None
        phase, _, gap = cmd
        ref = self.last_cmd
        if self.net is not None:
            x = observed(
                phase,
                mid,
                state.q,
                state.qd,
                state.width,
                ref,
                old,
                self.prev2,
                gap,
                link.age[i - 1] if i else 12,
            )
            mu = np.einsum("ij,ij->i", x, self.net)
            sample = mu if self.explore200 is None else mu + self.explore200[i]
            # Learned residual, with a short causal actuator filter.
            self.prev_shift = 0.58 * self.prev_shift + 0.42 * np.tanh(sample)
            out = ref.copy()
            q = ref[:7] + 0.035 * self.prev_shift[:7]
            # Use the current encoder state for every envelope evaluation.
            d = self.d
            if mid:
                self.d = self.inner_data
            try:
                out[:7] = Side.pd_target(self, phase, q, gap)
            finally:
                self.d = d
            out[7] = jaw_waypoint(
                ref[7] + 0.00065 * self.prev_shift[7],
                old[7],
                state.width,
                0.005,
                fast_close=True,
            )
            self.applied[-1] = self.last_cmd = out
            if self.explore200 is not None:
                self.trace.append((x, sample, mu))
        self.prev2 = old
        t = link.t
        self.actual_samples.append(
            (link.k, t.d.qpos[t.pos].copy(), t.d.qvel[t.vel].copy())
        )
        self.tip_actual.append(t.d.site_xpos[t.tip].copy())
        link.send(self.last_cmd)
        return phase, self.last_cmd, gap

    def execute(self, *args, **kw):
        raise RuntimeError("offline only")
