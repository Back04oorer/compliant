"""Reuse identical late-grip rollouts only. Run the complete new-seed audit directly."""

import json

import numpy as np

from .bench import batch, inputs, pool, stats, suite
from .evaluate import GROUPS, report
from .policy import OUT, load


def evaluate():
    w = load(OUT / "r14c.npz")
    prior = load(OUT / "r14b.npz")
    cols = np.r_[0:3, 7 : w.shape[1]]
    np.testing.assert_array_equal(prior[:, cols], w[:, cols])
    groups = ["audit", *GROUPS]
    with pool() as ex:
        for group in groups:
            jobs = suite(group)
            x = inputs(jobs)
            drive = x @ w
            if group == "audit":
                rows = batch(ex, jobs, drive)
            else:
                rows = json.loads((OUT / f"{group}_late.json").read_text())
                if [r["seed"] for r in rows] != [j[0] for j in jobs]:
                    raise ValueError("unmatched cases")
                idx = np.flatnonzero(drive[:, -1] > 0)
                # Lift logits 3:7 (and probe gains) are unused in the
                # inherited closing branch. All swing coefficients must match.
                np.testing.assert_array_equal(
                    (x @ load(OUT / "late.npz"))[:, 9:-1], drive[:, 9:-1]
                )
                for j, r in zip(
                    idx, batch(ex, [jobs[i] for i in idx], drive[idx]), strict=True
                ):
                    rows[j] = r
            for r, xrow in zip(rows, drive, strict=True):
                r["early"] = int(xrow[-1] > 0)
            (OUT / f"{group}_r14c.json").write_text(
                json.dumps(rows, allow_nan=False, default=lambda o: o.tolist())
            )
            st = stats(rows)
            print(
                group,
                st["ok"],
                st["faults"],
                sum(r["status"] == "veto" for r in rows),
                st["close"],
                st["drop"],
                st["distance"],
                flush=True,
            )
    report(groups, "r14c")


if __name__ == "__main__":
    evaluate()
