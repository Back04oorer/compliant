"""Replay failed cases with the original contact checker and identify colliders."""

from unittest.mock import patch

import numpy as np

from . import bench as b
from .report import read


def audit(task, mat):
    table = b.d.b.s.bench.physics.Table
    original = table.contacts
    hits = set()

    def check(t, name, **kwargs):
        touch, fault = original(t, name, **kwargs)
        if fault:
            for c in t.d.contact:
                if any(i in t.robot for i in c.geom) and not any(
                    i in t.parts[name] for i in c.geom
                ):
                    hits.add(
                        tuple(
                            t.names[i] or t.m.body(t.m.geom_bodyid[i]).name
                            for i in c.geom
                        )
                    )
        return touch, fault

    with patch.object(table, "contacts", check):
        rows = b.trial((task, mat, None))
    return rows[-1]["fault"] or ("ok" if rows[-1]["ok"] else "miss"), sorted(hits)


if __name__ == "__main__":
    from scripts.produce_dive23.evaluate import sequences

    b.d.b.init("holdout")
    for group, tasks in [
        ("new", b.pairs(600, 780125, 342000000)),
        ("repeat", sequences()),
        ("blind", b.pairs(600, 871954, 348000000)),
    ]:
        indices = set()
        for name in ("r23", "r24", "arc"):
            if (b.OUT / f"{group}_{name}.json").exists():
                indices.update(
                    i for i, seq in enumerate(read(group, name)) if seq[-1]["hard"]
                )
        for i in sorted(indices):
            for model in ("r23", "arc", "pair", "r24"):
                mat = b.BASE if model == "r23" else np.load(b.OUT / f"{model}.npz")["w"]
                print(group, i, model, audit(tasks[i], mat), flush=True)
