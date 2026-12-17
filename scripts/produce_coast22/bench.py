"""Offline r21 vs r22, paired by fruit, starting arm state, timing and contact DR."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_hz200.link import Link
from scripts.produce_rate.control import DualRate
from scripts.produce_reach21 import survey as s
from scripts.produce_reach21 import variant as v
from scripts.produce_reach21.middle import middle

from .measure import OUT, motion, resample
from .policy import SHAPE, Coast


class Recorded(Link):
    def __init__(self, db, seed, profile):
        super().__init__(db, seed, profile)
        if seed % 5 in (0, 1, 2):
            rng = np.random.default_rng(seed + 5556)
            clip = clocks[rng.integers(len(clocks))]
            rows = clip[(rng.integers(len(clip)) + np.arange(len(self.dt))) % len(clip)]
            at = np.rint(np.r_[0.0, np.cumsum(rows[:, 0])]).astype(int)
            self.dt = np.diff(at)
            self.age = at[:-1] - np.maximum.accumulate(
                at[:-1] - np.rint(rows[:, 1]).astype(int)
            )
            self.bridge_age = at[:-1] - np.maximum.accumulate(
                at[:-1] - np.rint(rows[:, 2]).astype(int)
            )
            self.profile = "recorded"


def init(bank="train"):
    global parent, clocks
    s.init()
    parent = np.load(s.OUT / "selected.npz")["w"]
    with np.load(OUT / f"{bank}_clocks.npz") as data:
        clocks = list(data.values())


def pool(n=10, bank="train"):
    return ProcessPoolExecutor(
        n, mp_context=mp.get_context("spawn"), initializer=init, initargs=(bank,)
    )


def sample(n, seed, offset):
    g = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        while True:
            if (i // 3) % 4 == 1:
                x, y = g.uniform([-0.48, 0.135], [-0.36, 0.185])
            else:
                x, y = g.uniform([-0.55, -0.165], [-0.26, 0.135])
            yaw = g.uniform(-np.pi, np.pi)
            if middle((x, y), yaw):
                break
        poses.append([x, y, yaw])
    return s.jobs(poses, offset, seed + 1)


def prepare(tasks):
    return s.bench.base.base.b.prepare(tasks)


def run(arg):
    task, weights, action = arg
    base = DualRate.next_target
    if isinstance(weights, tuple):
        matrix, delayed = weights
    else:
        matrix, delayed = weights, False
    coast = Coast(matrix, action, delayed=delayed)

    def controlled(actor, state):
        mid = actor.secondary
        cmd = base(actor, state)
        if weights is not None:
            coast.apply(actor, state, cmd, mid)
        return cmd

    with (
        patch.object(DualRate, "next_target", controlled),
        patch.object(s.bench, "Link", Recorded),
    ):
        r = v.run((task, middle, parent, None), clear_center=False)
    a = s.smooth.actor
    r["post"] = None
    if a.age17 == 61 and not r["hard"] and len(a.actual_samples) >= 122:
        samples = a.actual_samples[-122:]
        stamp, pos, qd = map(np.array, zip(*samples, strict=True))
        t = (stamp - stamp[0]) * 0.001
        p = np.array(a.tip_actual[-122:])
        m = motion(t, p, pos)
        m["endq"] = abs(qd[-4:]).max()
        m["end"] = np.linalg.norm(p[-1] - p[-5]) / (t[-1] - t[-5])
        m["final"] = p[-1]
        m["back"] = p[-1, 1] - m["turn_y"]
        m["open_duration"] = t[-1]
        m["joint_jerk"] = np.sqrt(
            np.mean((np.diff(resample(t, pos)[16::5], n=3, axis=0) / 0.025**3) ** 2)
        )
        r["post"] = m
        if weights is not None:
            assert coast.i == 122
    return r


def batch(ex, tasks, weights=None, actions=None):
    if actions is None:
        actions = [None] * len(tasks)
    return list(
        ex.map(
            run,
            ((t, weights, a) for t, a in zip(tasks, actions, strict=True)),
            chunksize=2,
        )
    )


def stats(rs):
    good = [r["post"] for r in rs if r["ok"] and r["post"]]
    return [
        len(rs),
        len(good),
        sum(r["hard"] for r in rs),
        sum(r["recontact"] for r in rs),
    ] + [
        round(float(np.mean([m[k] for m in good])), 4)
        for k in ("brake", "accel", "jerk", "dip", "slow", "coast", "back", "endq")
    ]


if __name__ == "__main__":
    init()
    jobs = prepare(sample(72, 1428, 270000000))
    with pool() as ex:
        for label, w in [("r21", None), ("filter", np.zeros(SHAPE))]:
            rs = batch(ex, jobs, w)
            print(label, stats(rs), flush=True)
            print(
                np.round(
                    np.mean([r["post"]["speed"] for r in rs if r["ok"]], axis=0), 2
                ),
                flush=True,
            )
