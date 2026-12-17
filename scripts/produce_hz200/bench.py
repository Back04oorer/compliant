"""Paired r19 / r20 simulations on the same plants and observation clocks."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_directness import bench as base
from scripts.produce_rate import bench as rates
from scripts.produce_side import bench as physics
from scripts.produce_smooth.bench import ClockBench
from sim.piper_fast_grasp.student_trial import jaw_gap_limit

from .link import Link, bank
from .policy import AXES, Motor
from .records import OUT


class Actor(Motor, base.Actor):
    pass


def init():
    global db
    db = bank()
    with patch.object(rates, "Actor", Actor):
        rates.init()
    base.base.b.prior.legacy.actor.predictor = np.load(OUT / "predict.npy")


def pool(n=14):
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=init)


def run(job):
    task, params, profile, *extras = job
    seed = task[0][0]
    legacy = base.base.b.prior.legacy
    a = legacy.actor
    a.predict_gain = 0.0
    if isinstance(params, tuple):
        a.predict_gain, params = params
    b = legacy.r10.env.b
    a.plant = plant = Link(db, seed, profile)
    a.settings = None if isinstance(params, str) and params == "100" else (0.5, 0.0)
    a.net = None if isinstance(params, str) else params[AXES]
    a.explore200 = None
    if extras:
        ns, sigma = extras
        a.explore200 = np.random.default_rng(ns).normal(0, sigma, (2204, 8))
    b.test_intervals = plant.dt
    original = b.run
    domain = physics.domain

    def setup(t, name, rng, strength):
        d = domain(t, name, rng, strength)
        plant.setup(t)
        return d

    def sample(*args, **kwargs):
        observe = kwargs["capture"]

        def full(t, phase, row):
            if not a.secondary:
                observe(t, phase, row)

        return original(*args, **dict(kwargs, capture=full))

    with (
        patch.object(ClockBench, "run", rates.clocks),
        patch.object(b, "run", sample),
        patch.object(physics, "domain", setup),
        patch.object(physics, "mj", plant),
    ):
        raw = base.run((task, rates.weights, None))
    n = len(a.applied)
    stamp, q, v = map(np.asarray, zip(*a.actual_samples))
    cmd = np.asarray(a.applied)
    if not np.array_equal(np.diff(stamp), plant.dt[: n - 1]):
        raise ValueError("clock mismatch")
    hard = (
        raw["fault"] not in ("", "unsettled")
        or max(raw["speed"], raw["guard"], raw["torque"]) >= 1
        or raw["margin"] <= 0
    )

    def rms(x):
        return float(np.sqrt(np.mean(x * x))) if x.size else 0.0

    t = stamp - stamp[0]
    s = np.arange(0, t[-1], 30)
    tip = np.stack([np.interp(s, t, col) for col in np.array(a.tip_actual).T], axis=1)
    jerk = rms(np.diff(tip, n=3, axis=0) / 0.03**3)
    pos = plant.traj[80 : stamp[-1] + 1 : 5, :7]
    row = {
        key: raw[key]
        for key in (
            "seed",
            "name",
            "ok",
            "mode",
            "fault",
            "status",
            "recontact",
            "speed",
            "guard",
            "torque",
            "margin",
            "distance",
            "rise",
            "work",
            "transfer",
            "release_ms",
            "lift",
        )
    }
    row.update(
        n=n,
        profile=plant.profile,
        hard=bool(hard),
        ok=int(raw["ok"] and not hard),
        total=t[-1] * 0.001,
        retries=len(raw["recoveries"]),
        contacts=raw["contact_ms"],
        jerk=rms(np.diff(pos, n=3, axis=0) / 0.005**3),
        tipjerk=jerk,
        curvature=rms(np.diff(cmd[:, :7], n=2, axis=0)),
        jaw_step=float(abs(np.diff(cmd[:, 7])).max()),
        actuation=plant.arm,
        jaw_lag=plant.jaw,
    )
    edge = slice(None, None, 2 if a.settings is None else 1)
    sensor = plant.traj[stamp - plant.age[:n]]
    bridge = plant.traj[stamp - plant.bridge_age[:n]]
    width = bridge[:, 7] - bridge[:, 8]
    limits = np.array(
        [
            jaw_gap_limit(u, w, fast_close=True)
            for u, w in zip(cmd[:, 7], width, strict=True)
        ]
    )
    excess = abs(cmd[:, 7] - width) - limits
    row.update(
        bridge_excess_mm=float(1000 * excess[edge].max()),
        bridge_rejects=int(np.sum(excess[edge] > 1e-8)),
        angle_gap=np.mean(abs(cmd[edge, :7] - sensor[edge, :7]), 0).tolist(),
        state_gap_p95=float(
            np.percentile(np.max(abs(bridge[edge, :7] - sensor[edge, :7]), axis=1), 95)
        ),
        duplicate=int(np.sum(np.diff((stamp - plant.age[:n])[edge]) == 0)),
    )
    if extras:
        x, actions, mu = map(np.asarray, zip(*a.trace))
        return (
            row,
            x.astype("f"),
            actions.astype("f"),
            mu.astype("f"),
            cmd,
            v,
            q,
            np.stack([s[1] for s in a.servo_samples]),
        )
    return row
