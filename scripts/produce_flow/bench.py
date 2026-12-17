"""Gauge both policies on matched physics, locks, start states and clocks."""

import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from scripts.produce_side import bench as physics
from scripts.produce_smooth import bench as base
from scripts.produce_smooth.evaluate import suite as old_suite
from scripts.produce_smooth.runtime import attach
from sim.piper_fast_grasp.produce_side import SPEED

from .policy import NAMES, OUT, FlowActor, features

BAG = OUT / "20261216_224538_cb8afcaa.mcap"
BAG_SHA = "2aa0f8942dc8ec6880a1f1185e948f543368a912b9d932a8b25ef5f6ec2d388f"


def recent():
    raw = BAG.read_bytes()
    if sha256(raw).hexdigest() != BAG_SHA:
        raise ValueError("unexpected r12 trace")
    rows = []
    for txt in re.findall(rb'\{"[^\x00]+?\}(?=\x00)', raw):
        r = json.loads(txt)
        if r["event"] == "target_accepted":
            assert r["action_id"] == len(rows) + 1
            rows.append(r)
        if r["event"] == "mit_confirmed" and rows:
            yield rows
            rows = []
    assert not rows


def latest():
    starts = []
    heights = []
    for rr in recent():
        r = rr[0]
        ts = np.asarray([x["monotonic"] for x in rr])
        periods = np.diff(np.rint(1000 * (ts - ts[0]))).astype(int)
        T = np.array(r["pose"])
        pose = [*T[:2, 3], np.arctan2(T[1, 0], T[0, 0])]
        starts.append(
            (
                np.asarray(r["q_in"]),
                r["width_in"],
                periods,
                r["phase"] == "transfer",
                pose,
                r["fruit"],
            )
        )
        heights.append(T[2, 3] + r["mesh_dz"])
    return starts, heights


def suite(group):
    if group == "latest":
        return [
            (
                42000000 + i * 3 + NAMES.index(name),
                pose,
                13 + i,
                0.0,
                True,
                0.0,
                "normal",
            )
            for i, (*_, pose, name) in enumerate(latest()[0])
        ]
    if group == "blind":
        return cases(np.random.default_rng(71431), 900, 48000000)
    if group == "unseen":
        return cases(np.random.default_rng(71498), 900, 49500000)
    if group == "release_test":
        return cases(np.random.default_rng(791217), 450, 52800000)
    return old_suite(group)


def cases(rng, n, offset):
    jobs = base.cases(rng, n, offset=offset, edge=0.34)
    # Mix the old and new real initial joints and command clocks.
    return [
        (s, p, int(rng.integers(0, 27)), d, c, v, m) for (s, p, i, d, c, v, m) in jobs
    ]


def inputs(jobs, starts):
    from scripts.produce_recovery.episodes import situation
    from scripts.produce_smooth.policy import CENTER

    return np.stack(
        [
            features(
                NAMES[s % 3],
                p if p is not None else situation(s, mode, CENTER)[0],
                starts[i][3],
            )
            for s, p, i, _, _, _, mode in jobs
        ]
    )


class Trace(base.Record, FlowActor):
    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.flow_samples = []

    def next_target(self, state):
        cmd = super().next_target(state)
        if cmd is not None:
            self.flow_samples.append(
                (
                    self.sample_stamp,
                    self.d.site_xpos[self.tip].copy(),
                    state.q.copy(),
                    state.width,
                    cmd[2],
                )
            )
        return cmd


class Clock(base.ClockBench):
    def run(self, *args, **kwargs):
        hook = kwargs["capture"]
        original = physics.place

        def place(t, *a, **kw):
            z0 = original(t, *a, **kw)
            # Exclude the physics warm-up from the first controller interval.
            self.a.sample_stamp = t.d.time
            return z0

        def sample(t, phase, row):
            self.a.sample_stamp = t.d.time
            hook(t, phase, row)

        kwargs["capture"] = sample
        if self.height is not None:
            kwargs["lock_z"] = self.height
        with patch.object(physics, "place", place):
            return super().run(*args, **kwargs)


def init():
    global heights
    base.init()
    a = Trace.trained()
    a.diagnostics = False
    attach(a)
    a.diagnostics = True
    a.trim = base.actor.trim
    more, heights = latest()
    base.starts.extend(more)
    base.actor = a
    base.r10.env.b = Clock()
    base.r10.env.b.a = a


def pool(workers):
    return ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=init
    )


def metrics(phases, targets, samples):
    t, tips, q, width, gap = map(np.asarray, zip(*samples))
    t = t - t[0]
    p = np.asarray(phases)
    z = tips[:, 2]
    dt = np.diff(t)
    sp = np.linalg.norm(np.diff(tips, axis=0), axis=1) / dt
    active = np.flatnonzero(p == "swing")
    probe = np.flatnonzero(p == "probe")
    dip = valley = stall = up = tip_speed = width_saved = zm = 0.0
    if len(active) and len(probe):
        j = active[0]
        k = probe[-1]
        while k > 0 and p[k - 1] == "probe":
            k -= 1
        u = z[k : j + 12]
        dip = 1000 * float(max(np.maximum.accumulate(u) - u))
        speed = np.convolve(sp, np.ones(4) * 0.25, "same")
        valley = float(np.min(speed[j - 2 : j + 8]))
        stall = float(dt[k : j + 10][speed[k : j + 10] < 0.1].sum())
        tip_speed = float(max(speed[j - 1 :]))
        up = float(max(np.diff(z[j - 1 :]) / dt[j - 1 :]))
        before = np.flatnonzero(p[:k] == "descend")
        if len(before):
            opening = np.flatnonzero((gap[:k] <= 0.019) & (np.arange(k) >= before[-1]))
            if len(opening):
                width_saved = 1000 * (gap[before[0] - 1] - width[opening[0]])
        opened = active[gap[active] >= 0.08]
        if len(opened):
            zm = float(z[opened[0]])
    low = float(np.sum(dt[(z[:-1] < 0.045) & (sp < 0.08)]))
    # Target action differences, actual joint acceleration, and fingertip
    # jerk. Scale finite differences by the *actual* elapsed time.
    drive = np.degrees(np.diff(targets, axis=0))
    rate = float(np.sqrt(np.mean(drive**2)))
    curvature = np.diff(drive, axis=0)
    group = np.sqrt(np.mean(curvature**2, axis=0))
    vel = np.diff(q, axis=0) / dt[:, None]
    acc = np.diff(vel, axis=0) / ((dt[1:] + dt[:-1]) * 0.5)[:, None]
    accel = np.sqrt(np.mean(acc**2, axis=0))
    effort = np.sqrt(np.mean((vel / SPEED) ** 2, axis=0))
    cut = (p[2:] == "probe") | (p[2:] == "swing")
    hand = float(np.sqrt(np.mean(curvature[cut] ** 2))) if np.any(cut) else 0.0
    # 30 ms chord suppresses encoder quantisation without changing physics.
    h = 0.03
    grid = np.arange(0, t[-1], h)
    path = np.stack([np.interp(grid, t, col) for col in tips.T], axis=1)
    jerk = (
        float(np.sqrt(np.mean((np.diff(path, n=3, axis=0) / h**3) ** 2)))
        if len(grid) > 3
        else 0.0
    )
    return {
        "dip": dip,
        "valley": valley,
        "stall": stall,
        "low": low,
        "tip": tip_speed,
        "up": up,
        "preclose": width_saved,
        "zopen": zm,
        "rate": rate,
        "axis": group.tolist(),
        "acc_axis": accel.tolist(),
        "imbalance": float(np.std(effort)),
        "hand": hand,
        "tip_jerk": jerk,
    }


def run(job):
    task, flow_action = job
    seed, _, start, *_ = task
    a = base.actor
    a.flow_action = flow_action
    base.r10.env.b.height = heights[start - 13] if 42000000 <= seed < 42000100 else None
    row = base.run((task, None))
    tags, cmd = zip(*a.history)
    row.update(metrics(tags, cmd, a.flow_samples))
    return row


def batch(ex, jobs, actions):
    return list(ex.map(run, zip(jobs, actions), chunksize=2))


def stats(rows):
    from collections import Counter

    good = [r for r in rows if r["ok"]]
    out = {
        "n": len(rows),
        "ok": len(good),
        "faults": dict(Counter(r["fault"] for r in rows if r["fault"])),
    }
    for key in [
        "dip",
        "valley",
        "stall",
        "low",
        "total",
        "launch",
        "distance",
        "up",
        "tip",
        "preclose",
        "zopen",
        "rough",
        "hand",
        "jerk",
        "tip_jerk",
        "rate",
        "imbalance",
    ]:
        out[key] = round(float(np.mean([r[key] for r in good])), 5) if good else None
    for key in ["speed", "guard", "torque", "margin"]:
        out[key] = round(
            float((min if key == "margin" else max)(r[key] for r in rows)), 5
        )
    return out
