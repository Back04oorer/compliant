"""Replay the December 17 starts with the original feedback clocks."""

import json
from unittest.mock import patch

import mujoco as mj
import numpy as np

from scripts.produce_flow import bench as logs

from . import bench
from .policy import OUT


def replay(mat):
    logs.BAG = OUT / "real.mcap"
    logs.BAG_SHA = "e2644a7bb50ae91ce1baa8c3eb9d820db6c60e60b4fe0770201ba286cb228059"
    measured = []
    bench.init()
    a = bench.b.prior.legacy.actor
    for rr in logs.recent():
        x = []
        for r in rr:
            a.d.qpos[a.pos] = r["q_in"]
            mj.mj_forward(a.m, a.d)
            x.append(a.d.site_xpos[a.tip].copy())
            if r["phase"] == "probe":
                break
        measured.append(
            {
                "name": r["fruit"],
                "start": x[0].tolist(),
                "path": np.linalg.norm(np.diff(x, axis=0), axis=1).sum(),
                "straight": np.linalg.norm(x[-1] - x[0]),
                "sec": r["monotonic"] - rr[0]["monotonic"],
            }
        )
    (OUT / "measured.json").write_text(json.dumps(measured, indent=2))
    starts = logs.latest()[0]
    jobs = [
        (129000000 + i * 3 + logs.NAMES.index(name), pose, i, 0.0, True, 0.0, "normal")
        for i, (*_, pose, name) in enumerate(starts)
    ]
    # Rebuild all context-conditioned layers with the correct transfer flag.
    legacy = bench.b.prior.legacy
    with (
        patch.object(legacy, "starts", starts),
        patch.object(bench.b.prior.b, "inputs", lambda jobs: logs.inputs(jobs, starts)),
    ):
        tasks = bench.b.prepare(jobs)
        for model, w in [("old", None), ("new", mat)]:
            rows = [bench.run((task, w, None)) for task in tasks]
            bench.report("log_" + model, rows)
            print(
                "replay", [(i, r["fault"]) for i, r in enumerate(rows) if not r["ok"]]
            )
            (OUT / f"replay_{model}.json").write_text(
                json.dumps(rows, default=lambda x: x.tolist())
            )


def main():
    mat = np.load(OUT / "r18.npz")["efficiency"]
    with bench.pool() as ex:
        for group, tasks in [
            ("holdout", bench.cases(1800, 71214, 136800000)),
            ("blind", bench.cases(1200, 123219, 126900000)),
            (
                "shift",
                bench.b.prepare(
                    bench.b.prior.cases(
                        71299,
                        {"moved": 90, "shift": 60, "blocked": 30, "absent": 30},
                        127500000,
                    )
                ),
            ),
        ]:
            ref = bench.batch(ex, tasks)
            rows = bench.batch(ex, tasks, mat)
            idx = [
                i for i, (old, r) in enumerate(zip(ref, rows)) if old["ok"] and r["ok"]
            ]
            for model, data in [("old", ref), ("new", rows)]:
                bench.report(group + "_" + model, data)
                bench.report(group + "_paired_" + model, [data[i] for i in idx])
                (OUT / f"{group}_{model}_rows.json").write_text(
                    json.dumps(data, default=lambda x: x.tolist())
                )
        known = bench.cases(6000, 177812, 118200000)
        hard = [known[1570], known[5185], bench.cases(1200, 803120, 122100000)[132]]
        for model, w in [("old", None), ("new", mat)]:
            rows = bench.batch(ex, hard, w)
            (OUT / f"regression_{model}.json").write_text(
                json.dumps(rows, default=lambda x: x.tolist())
            )
        replay(mat)


if __name__ == "__main__":
    main()
