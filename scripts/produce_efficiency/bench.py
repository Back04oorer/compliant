"""Paired MuJoCo rollouts from measured starts, with 1 ms contact checks."""

import json
from unittest.mock import patch

import numpy as np

from scripts.produce_separation import bench as b
from scripts.produce_separation import policy as p

from .policy import OUT, Efficient


class Actor(Efficient, b.Actor):
    pass


def init():
    global w17
    with patch.object(b, "Actor", Actor):
        b.init()
    w17 = p.load(p.OUT / "r17d.npz")


def pool(n=14):
    with patch.object(b, "init", init):
        return b.pool(n)


def cases(n, seed, offset):
    return b.prepare(b.prior.b.cases(np.random.default_rng(seed), n, offset))


def run(args):
    task, w, z = args
    a = b.prior.legacy.actor
    a.weights18 = w
    a.action18 = z
    r = b.run((task, None, w17, False))
    tags = [i for i, _ in a.history]
    t, x, _q, *_ = map(np.array, zip(*a.flow_samples))
    j = tags.index("probe") if "probe" in tags else len(tags) - 1
    track = x[: j + 1]
    length = np.linalg.norm(np.diff(track, axis=0), axis=1).sum()
    r.update(
        obs=a.start18.tolist(),
        path=length,
        extra=length - np.linalg.norm(x[0] - x[j]),
        pick=t[j] - t[0],
        upward=np.maximum(0, np.diff(track[:, 2])).sum(),
        back=0.0,
        cross=0.0,
        drop18=0.0,
        end=0.0,
        peak18=0.0,
        z18=0.0,
    )
    if a.age17 >= 34:
        k = len(x) - a.age17 + 21
        ret = x[k:]
        delta = ret[-1] - ret[0]
        v = np.linalg.norm(ret[3:] - ret[:-3], axis=1) / (t[k + 3 :] - t[k:-3])
        r.update(
            back=delta[1],
            cross=delta[0],
            drop18=-delta[2],
            end=v[-1],
            peak18=v.max(),
            z18=ret[:, 2].min(),
        )
    return r


def batch(ex, items, w=None, actions=None):
    if actions is None:
        actions = [None] * len(items)
    return list(
        ex.map(
            run,
            ((task, w, z) for task, z in zip(items, actions, strict=True)),
            chunksize=1,
        )
    )


def report(name, rows):
    stats = b.stats(rows)
    good = [r for r in rows if r["ok"]]
    for key in (
        "path",
        "extra",
        "pick",
        "upward",
        "back",
        "drop18",
        "cross",
        "end",
        "peak18",
        "z18",
        "variation",
        "total",
    ):
        stats[key] = np.mean([r[key] for r in good])
    print(
        name,
        stats["ok"],
        stats["recontact"],
        len(stats["hard"]),
        *(
            round(stats[k], 4)
            for k in (
                "path",
                "extra",
                "pick",
                "back",
                "drop18",
                "cross",
                "end",
                "peak18",
                "variation",
                "total",
                "guard",
                "torque",
            )
        ),
        flush=True,
    )
    (OUT / f"{name}.json").write_text(json.dumps(stats, indent=2))
    return stats
