"""Carry the actual settled simulation joint state into the next supplied trial."""

import sys
from unittest.mock import patch

import numpy as np

from . import bench as b
from .evaluate import assess, selected
from .measure import dump


def chain(job):
    first, second, head = job
    r = b.run((first, head, None))
    if not r["ok"]:
        return [r]
    t = b.s.smooth.actor.plant.t
    q = t.d.qpos[t.pos].copy()
    w = float(-np.diff(t.d.qpos[t.fingers]).item())
    starts = b.s.smooth.starts.copy()
    original = starts[1]
    assert original[3] and second[0][2] == 1
    starts[1] = (q, w, *original[2:])
    with patch.object(b.s.smooth, "starts", starts):
        nxt = b.run((second, head, None))
        actor = b.s.smooth.actor
        np.testing.assert_allclose(q, actor.actual_samples[0][1], atol=0.003)
    return [r, nxt]


if __name__ == "__main__":
    extended = sys.argv[1:] == ["--extended"]
    n, offset = (360, 3000000) if extended else (90, 0)
    first = b.prepare(b.sample(n, 99732 + offset, 288000000 + offset))
    second = b.sample(n, 86213 + offset, 288300000 + offset)
    second = b.prepare([(seed, p, 1, *rest) for seed, p, _, *rest in second])
    # Shuffle the second prop class, retaining several consecutive same-class pairs.
    np.random.default_rng(21792 + offset).shuffle(second)
    out = []
    with b.pool(7 if extended else 5, "holdout") as ex:
        for name, w in [("r21", None), ("r22", (selected(True), extended))]:
            trials = list(
                ex.map(chain, ((x, y, w) for x, y in zip(first, second, strict=True)))
            )
            out.append(trials)
            both = [t[1] for t in trials if len(t) > 1]
            print(name, "second", assess(both), flush=True)
            dump(("extended_" if extended else "transfer_") + name + ".json", trials)
    paired = [(p[1], q[1]) for p, q in zip(*out, strict=True) if len(p) == len(q) == 2]
    print(
        "paired",
        len(paired),
        [sum(r[i]["ok"] for r in paired) for i in range(2)],
        flush=True,
    )
    print(
        "time",
        [
            np.mean([r[i]["total"] for r in paired if all(j["ok"] for j in r)])
            for i in range(2)
        ],
    )
