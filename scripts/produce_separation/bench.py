"""Paired rollouts, including a millisecond contact audit."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_retry import bench as prior
from scripts.produce_retry import policy as parent

from .policy import OUT, Separate, check_base
from .trace import Trace, write


class Actor(Separate, prior.Actor):
    pass


def init():
    with patch.object(prior, "Actor", Actor):
        prior.init()


def pool(workers=14):
    return ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=init
    )


def prepare(jobs):
    x, p, z = prior.actions(jobs)
    return list(zip(jobs, p, z, x @ check_base(), strict=True))


def suite(name):
    if name == "pickup":
        return prepare(prior.b.cases(np.random.default_rng(193264), 9000, 116100000))
    if name == "blind":
        return prepare(prior.b.cases(np.random.default_rng(86219), 1800, 114900000))
    if name == "learn":
        cases = prior.b.cases(np.random.default_rng(83702), 1350, 101100000)
        cases += prior.cases(
            170078, {"moved": 180, "blocked": 60, "shift": 90}, 101900000
        )
        bank = prior.suite("mine")
        picks = json.loads((parent.OUT / "training_retries.json").read_text())
        cases += [bank[j] for j in picks[52:]]
        return prepare(cases)
    if name == "dev":
        return prepare(
            prior.b.cases(np.random.default_rng(728036), 360, 103100000)
            + prior.cases(37804, {"moved": 60, "shift": 60}, 103400000)
        )
    if name == "holdout":
        return prepare(prior.b.cases(np.random.default_rng(405281), 2400, 108100000))
    if name == "shifted":
        return prepare(
            prior.cases(
                90576,
                {"moved": 210, "double": 90, "shift": 120, "blocked": 90, "absent": 60},
                108300000,
            )
        )
    return prepare(prior.suite(name))


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def run(job):
    task, action, weights, record = job
    a = prior.legacy.actor
    a.action17 = action
    a.weights17 = weights
    trace = Trace(a, record)
    with trace.attach():
        row = prior.run(task)
    row.update(context=a.context17, before=a.before17, **trace.metrics())
    if record:
        row["samples"] = trace.log
    if bool(row["recontact"]) != (trace.hit is not None):
        raise ValueError(("mismatched recontact", row["seed"]))
    return row


def batch(ex, items, actions=None, weights=None, record=False):
    if actions is None:
        actions = [None] * len(items)
    return list(
        ex.map(
            run,
            (
                (task, z, weights, record)
                for task, z in zip(items, actions, strict=True)
            ),
            chunksize=2,
        )
    )


def stats(rows):
    good = [r for r in rows if r["ok"]]
    flight = [r for r in rows if r["release_ms"] is not None]
    touch = [r for r in flight if r["recontact"]]
    hard = [
        (r["seed"], r["fault"])
        for r in rows
        if r["fault"] not in ("", "unsettled")
        or max(r["speed"], r["torque"], r["guard"]) >= 1
    ]
    retry = [r for r in rows if r["recoveries"] and r["mode"] != "absent"]
    out = {
        "n": len(rows),
        "ok": len(good),
        "released": len(flight),
        "recontact": len(touch),
        "hard": hard,
        "recontact_rate": len(touch) / len(flight) if flight else None,
        "impulse": sum(r["impulse"] for r in rows),
        "contact_ms": sum(r["contact_ms"] for r in rows),
        "retry": len(retry),
        "retry_held": sum(any(z["held"] for z in r["recoveries"]) for r in retry),
        "retry_ok": sum(r["ok"] for r in retry),
        "retry_hit": sum(r["recontact"] for r in retry),
    }
    for k in ("speed", "guard", "torque"):
        out[k] = max(r[k] for r in rows)
    for k in (
        "distance",
        "total",
        "tip_jerk",
        "launch",
        "rise",
        "turn",
        "drop",
        "wrist",
        "fraction",
    ):
        out[k] = float(np.mean([r[k] for r in good])) if good else None
    return out


def report(tag, rows):
    s = stats(rows)
    print(
        tag,
        *[
            round(s[k], 4) if s[k] is not None else None
            for k in (
                "n",
                "ok",
                "released",
                "recontact",
                "impulse",
                "retry",
                "retry_ok",
                "retry_hit",
                "distance",
                "rise",
                "tip_jerk",
                "guard",
                "torque",
            )
        ],
        s["hard"][:2],
        flush=True,
    )
    return s


if __name__ == "__main__":
    with pool() as ex:
        for name in ("dev", "learn"):
            data = batch(ex, suite(name))
            write(name + "_r16d", data)
            report(name, data)
