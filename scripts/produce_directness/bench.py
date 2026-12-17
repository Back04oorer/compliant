"""Paired original clocks and dynamics with additional low-start sampling."""

import json
from unittest.mock import patch

import numpy as np

from scripts.produce_efficiency import bench as base
from scripts.produce_efficiency.policy import OUT as OLD

from .policy import OUT, Directness


class Actor(Directness, base.Actor):
    pass


def init():
    global w18
    with patch.object(base, "Actor", Actor):
        base.init()
    w18 = np.load(OLD / "r18.npz")["efficiency"]


def pool(n=14):
    with patch.object(base, "init", init):
        return base.pool(n)


def cases(n, seed, offset, low=0):
    rng = np.random.default_rng(seed)
    jobs = base.b.prior.b.cases(rng, n, offset)
    for i in rng.choice(n, int(n * low), replace=False):
        s, p, _, dr, c, v, m = jobs[i]
        jobs[i] = (s, p, int(rng.choice([0, 2, 13])), dr, c, v, m)
    return base.b.prepare(jobs)


def shifted(seed, offset, scale=1):
    return base.b.prepare(
        base.b.prior.cases(
            seed,
            {
                k: n * scale
                for k, n in {
                    "moved": 36,
                    "shift": 18,
                    "double": 12,
                    "blocked": 12,
                    "absent": 6,
                }.items()
            },
            offset,
        )
    )


def run(job):
    task, w, z = job
    a = base.b.prior.legacy.actor
    a.weights19 = w
    a.action19 = z
    r = base.run((task, w18, None))
    _t, x, q, aperture, gap = map(np.array, zip(*a.flow_samples))
    tags = [i for i, _ in a.history]
    j = tags.index("probe") if "probe" in tags else len(tags) - 1
    dif = np.diff(q[: j + 1], axis=0)
    joint = np.abs(dif).sum(0) - abs(q[j] - q[0])
    motion = [s["motion"] for s in r["recoveries"] if s["motion"] is not None]
    r.update(
        input=a.obs19.tolist(),
        low=bool(x[0, 2] < 0.205),
        joint=float(joint.sum()),
        joints=joint.tolist(),
        length=np.linalg.norm(np.diff(x, axis=0), axis=1).sum(),
        close_z=x[j, 2],
        gap=gap[j - 1],
        width=aperture[j],
        retry_path=sum(s["path"] for s in motion),
        retry_s=sum(s["seconds"] for s in motion),
        retry_up=sum(s["up"] for s in motion),
    )
    return r


def batch(ex, tasks, w=None, actions=None):
    if actions is None:
        actions = [None] * len(tasks)
    return list(
        ex.map(
            run,
            ((task, w, z) for task, z in zip(tasks, actions, strict=True)),
            chunksize=1,
        )
    )


def report(tag, rows, save=True):
    stat = base.b.stats(rows)
    good = [r for r in rows if r["ok"]]
    stat["absent_swing"] = sum(
        r["status"] == "swing" and r["mode"] == "absent" for r in rows
    )
    stat["first_held"] = sum(bool(r["tests"] and r["tests"][0]["held"]) for r in rows)
    for k in (
        "path",
        "extra",
        "joint",
        "pick",
        "upward",
        "length",
        "total",
        "rough",
        "variation",
        "back",
        "tip_jerk",
        "width",
    ):
        stat[k] = float(np.mean([r[k] for r in good])) if good else None
    for k in ("retry_path", "retry_up", "retry_s"):
        items = [r[k] for r in rows if r[k]]
        stat[k] = float(np.mean(items)) if items else 0.0
    print(
        tag,
        stat["ok"],
        stat["recontact"],
        len(stat["hard"]),
        stat["retry_ok"],
        stat["retry"],
        *(
            round(stat[k] or 0.0, 4)
            for k in (
                "extra",
                "joint",
                "pick",
                "length",
                "variation",
                "tip_jerk",
                "retry_path",
                "guard",
                "torque",
            )
        ),
        flush=True,
    )
    if save:
        (OUT / f"{tag}.json").write_text(json.dumps(stat, indent=2))
    return stat
