"""MuJoCo, command clocks and per-retry contact scoring, offline only."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_blend import bench as b
from scripts.produce_blend.audit import suite as previous
from sim.piper_fast_grasp.produce_recovery import LABELS, OPEN

from .policy import Recovery, base, check_base

legacy = b.prev.old.base
R10 = legacy.r10


class Actor(Recovery, b.Recorder):
    pass


def init():
    with patch.object(b, "Recorder", Actor):
        b.init()


def pool(n=14):
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=init)


def scenario(rng, seed, mode):
    return (
        seed,
        None,
        int(rng.integers(27)),
        float(rng.choice([0.08, 0.24, 0.38])),
        bool(rng.integers(2)),
        float(rng.choice([0.0, 0.045])),
        mode,
    )


def cases(seed, counts, start):
    rng = np.random.default_rng(seed)
    return [
        scenario(rng, start + i, mode)
        for i, mode in enumerate(m for m, n in counts.items() for _ in range(n))
    ]


def suite(group):
    if group == "mine":
        return b.cases(np.random.default_rng(10924), 4200, 95110000)
    if group == "test":
        return b.cases(np.random.default_rng(67294), 3000, 98120000)
    if group == "dev":
        return cases(
            11023, {"moved": 60, "double": 30, "shift": 18, "absent": 6}, 91080000
        )
    if group == "fresh":
        return cases(38169, {"moved": 300, "double": 150, "absent": 60}, 93210000)
    if group == "small":
        return cases(92037, {"shift": 150, "blocked": 90}, 93810000)
    if group == "natural":
        return b.cases(np.random.default_rng(49262), 1200, 94920000)
    return previous(group)


def measure(tips, times, phases, start, end):
    # Compare the complete recovery interval from OPEN to the next test
    # lift. Never reward shorter retries by measuring the idle part alone.
    s = slice(start, end + 1)
    t = np.asarray(times)[s]
    x = np.asarray(tips)[s]
    if len(t) < 2:
        return None
    grid = np.arange(t[0], t[-1], 0.01)
    interp = np.column_stack([np.interp(grid, t, axis) for axis in x.T])
    v = (interp[4:] - interp[:-4]) / 0.04
    speed = np.linalg.norm(v, axis=1)
    desc = next((i for i in range(start, end) if phases[i] == "descend"), None)
    return {
        "seconds": float(t[-1] - t[0]),
        "peak": float(x[:, 2].max()),
        "up": float(x[:, 2].max() - x[0, 2]),
        "path": float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()),
        "still": float(0.01 * np.count_nonzero(speed < 0.05)),
        "turn": float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum()),
        "down": float(times[desc] - t[0]) if desc is not None else None,
        "top": float(np.max(speed, initial=0)),
    }


def events(a, raw):
    p = [ph for ph, _ in a.history]
    times, tips, *_ = zip(*a.flow_samples)
    tests = []
    for (tick, _, choice, permit), (count, rise, held) in zip(
        raw["probes"], raw["carried"], strict=True
    ):
        tests.append(
            {
                "tick": int(tick),
                "choice": LABELS[choice],
                "held": bool(held),
                "rise": rise,
                "contacts": count,
                "permit": permit,
            }
        )
    recoveries = []
    for i, row in enumerate(tests):
        if row["choice"] != LABELS[OPEN]:
            continue
        start = row["tick"] - 1
        stop = next((j for j in range(start, len(p)) if p[j] == "probe"), None)
        next_test = tests[i + 1] if i + 1 < len(tests) else None
        motion = measure(tips, times, p, start, stop) if stop is not None else None
        recoveries.append(
            {
                "start": start,
                "until_probe": stop,
                "motion": motion,
                "held": bool(next_test and next_test["held"]),
                "released_held": row["held"],
            }
        )
    return tests, recoveries


def run(args):
    job, prior, blend, action = args
    a = legacy.actor
    a.recovery_action = action
    original = R10.episode

    def record(*args, **kwargs):
        nonlocal raw
        tr, raw = original(*args, **kwargs)
        return tr, raw

    raw = None
    with patch.object(R10, "episode", record):
        result = b.run((job, prior, blend))
    tests, retries = events(a, raw)
    result.update(
        tests=tests,
        recoveries=retries,
        mode=job[-1],
        gave_up=int(raw["gave_up"]),
        locks=[list(pt) for pt in a.fresh],
    )
    return result


def actions(jobs):
    x = b.inputs(jobs)
    return x, x @ base.check_base(), base.project(x, check_base())


def batch(ex, jobs, prior, blend, z=None):
    if z is None:
        z = [None] * len(jobs)
    return list(ex.map(run, zip(jobs, prior, blend, z, strict=True), chunksize=1))


def summary(rows):
    present = [r for r in rows if r["mode"] != "absent"]
    lost = [r for r in rows if r["mode"] == "absent"]
    retry = [r for r in present if r["recoveries"]]
    attempts = [event for r in retry for event in r["recoveries"]]
    motions = [e["motion"] for e in attempts if e["motion"] is not None]
    out = b.stats(rows)
    out.update(
        present=len(present),
        first_held=sum(
            int(bool(r["tests"] and r["tests"][0]["held"])) for r in present
        ),
        first_ok=sum(r["ok"] for r in present if not r["recoveries"]),
        retry_cases=len(retry),
        retry_attempts=len(attempts),
        relocks=sum(len(r["locks"]) for r in retry),
        first_retry_held=sum(r["recoveries"][0]["held"] for r in retry),
        retry_held=sum(any(z["held"] for z in r["recoveries"]) for r in retry),
        retry_attempt_held=sum(z["held"] for z in attempts),
        retry_ok=sum(r["ok"] for r in retry),
        first_retry_ok=sum(r["ok"] for r in retry if len(r["recoveries"]) == 1),
        gave_up=sum(r["gave_up"] for r in rows),
        lost=len(lost),
        lost_swing=sum(r["status"] == "swing" for r in lost),
        lost_retry=sum(r["retry"] for r in lost),
        motion_n=len(motions),
        hard=[
            (r["seed"], r["fault"]) for r in rows if r["fault"] not in ("", "unsettled")
        ],
    )
    for key in ("seconds", "up", "peak", "path", "still", "turn", "down", "top"):
        valid = [e[key] for e in motions if e[key] is not None]
        out["recovery_" + key] = round(float(np.mean(valid)), 6) if valid else None
    for key in (
        "retry_ok",
        "retry_held",
        "first_retry_held",
        "first_retry_ok",
        "retry_attempt_held",
    ):
        denominator = len(attempts) if key == "retry_attempt_held" else len(retry)
        out[key + "_rate"] = out[key] / denominator if denominator else None
    return out
