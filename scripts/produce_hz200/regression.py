"""Check the simulated corner collision and jaw feedback failure seeds."""

import numpy as np

from .audit import evaluate
from .bench import base, pool
from .compare import good, read
from .records import OUT, write


def suite():
    tasks = []
    for name, group in [
        ("blind", base.cases(360, 733613, 225500000, 0.15)),
        ("normal", base.cases(600, 21351, 214500000, 0.15)),
    ]:
        prior = [read(name, k) for k in ("100", "split", "r20b")]
        for i, t in enumerate(group):
            if any(r[i]["hard"] or r[i]["bridge_rejects"] for r in prior):
                tasks.append(t)
    return tasks


if __name__ == "__main__":
    tasks = suite()
    data = {}
    with pool() as ex:
        for ep in [14, 28, 42, 56]:
            w = np.load(OUT / f"b_epoch_{ep}.npz")["w"]
            for gain in (0.6, 0.78, 1.0):
                r = evaluate(ex, tasks, (gain, w))
                print(
                    ep,
                    gain,
                    sum(map(good, r)),
                    len(r),
                    [x["seed"] for x in r if x["hard"]],
                    [x["seed"] for x in r if x["bridge_rejects"]],
                    flush=True,
                )
                data[f"{ep}_{gain}"] = r
    write("regression", data)
