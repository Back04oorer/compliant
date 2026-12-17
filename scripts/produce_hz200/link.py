"""Ack-clock plant and delayed encoder observations, only for the 1 ms MuJoCo bench."""

import json

import mujoco as mj
import numpy as np

from .records import OUT

UNIT = np.deg2rad(0.001)


def bank():
    with np.load(OUT / "clocks.npz") as c:
        return json.loads((OUT / "plant.json").read_text()), list(c.values())


class Link:
    mj_setConst = staticmethod(mj.mj_setConst)

    def __init__(self, db, seed, profile):
        fit, clips = db
        rng = np.random.default_rng(234509 + seed)
        j = int(rng.integers(len(clips)))
        self.arm, self.jaw = fit["calibration_delays"][j]
        self.kd = np.array(fit["kd"]) * rng.uniform(0.982, 1.018, 7)
        self.window = int(rng.integers(25, 31))
        # Resample contiguous runs of measured age and receipt spacing together.
        clip = clips[j]
        pair = clip[(rng.integers(len(clip)) + np.arange(1102)) % len(clip)]
        delta, age, newer = pair.T
        if profile == "mix":
            profile = rng.choice(["fixed", "paced", "legacy"], p=[0.22, 0.45, 0.33])
        self.profile = profile
        if profile == "legacy":
            n = np.diff(np.rint(np.r_[0, np.cumsum(delta)])).astype(int)
            first = np.clip(
                np.rint(0.5 * n + rng.uniform(-0.75, 0.75, len(n))).astype(int),
                1,
                n - 1,
            )
            intervals = np.column_stack((first, n - first)).ravel()
        elif profile == "paced":
            # 200 Hz scheduler model, bounded variation, no actual CAN timings at 200 Hz.
            offset = rng.choice([-1, 0, 1], 2205, p=[0.1, 0.8, 0.1])
            intervals = 5 + np.diff(offset)
        elif profile == "fixed":
            intervals = np.full(2204, 5)
        else:
            raise ValueError(profile)
        self.dt = intervals
        at = np.r_[0, np.cumsum(intervals[:-1])]
        # Odd samples are an approximation. A newly delivered CAN sample can
        # supersede the prior value, but time can never run backwards.
        ages = np.repeat(age, 2)
        ages[1::2] = 0.5 * (age + np.roll(age, -1)) + rng.normal(0, 1.3, len(age))
        tick = np.maximum.accumulate(np.rint(at - np.maximum(ages, 1)).astype(int))
        self.age = at - tick
        self.bridge_age = at - np.maximum.accumulate(
            np.minimum(at, np.rint(tick + np.repeat(newer, 2)).astype(int))
        )
        self.profile_index = j
        self.k = 0
        self.index = 0
        self.anchor = None

    def setup(self, t):
        self.t = t
        t.m.actuator_biasprm[:7, 2] *= self.kd
        assert abs(t.m.opt.timestep - 0.001) < 1e-10
        self.pos = np.r_[t.pos, t.fingers]
        length = int(self.dt.sum()) + 120
        self.traj = np.empty((length, 9))
        self.control = np.empty((length, 9))
        self.k = 80

    def begin(self, seed):
        init = np.r_[seed[:7], seed[7] / 2, -seed[7] / 2]
        self.control[: self.k + 1] = init
        self.traj[: self.k + 1] = init

    def send(self, cmd):
        i = self.k
        n = self.dt[self.index]
        self.control[i + self.arm : i + self.arm + n, :7] = cmd[:7]
        w = cmd[7] * 0.5
        self.control[i + self.jaw : i + self.jaw + n, 7:] = [w, -w]
        self.index += 1

    def read(self):
        i = self.k - self.age[self.index]
        x = self.traj[i]
        p = np.rint(x[:7] / UNIT)
        v = (p - np.rint(self.traj[i - self.window, :7] / UNIT)) * (
            1000 * UNIT / self.window
        )
        return p * UNIT, v, round(float(x[7] - x[8]), 6)

    def mj_step(self, m, d):
        # Bench.place warms up through its own unmodified mujoco module.
        if self.anchor is not None:
            d.ctrl[:] = self.control[self.k]
        mj.mj_step(m, d)
        self.k += 1
        self.traj[self.k] = d.qpos[self.pos]

    def enable(self, seed):
        self.begin(seed)
        self.control[self.k : self.k + max(self.arm, self.jaw)] = self.control[
            self.k - 1
        ]
        self.anchor = self.k

    def stop(self):
        self.anchor = None
