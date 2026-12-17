"""Paired holdout plus carrot and feedback-clock replay."""

import json
import sys
from unittest.mock import patch

import numpy as np

from scripts.produce_flow import bench as clocks

from . import bench, incident
from .policy import OUT


def save(tag, data):
    (OUT / f"{tag}.json").write_text(
        json.dumps(data, allow_nan=False, default=lambda x: x.tolist())
    )


def carrot():
    rows, _ = incident.read()
    r = rows[0]
    pose = np.array(r["pose"])
    dt = np.diff(
        np.rint(1000 * (np.array([i["monotonic"] for i in rows]) - r["monotonic"]))
    ).astype(int)
    xyz = [*pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])]
    return (np.array(r["q_in"]), r["width_in"], dt, False, xyz, "carrot"), pose[
        2, 3
    ] + r["mesh_dz"]


def replay(mat, tag):
    bench.init()
    legacy = bench.base.b.prior.legacy
    from scripts.produce_efficiency.policy import OUT as OLD

    with (
        patch.object(clocks, "BAG", OLD / "real.mcap"),
        patch.object(
            clocks,
            "BAG_SHA",
            "e2644a7bb50ae91ce1baa8c3eb9d820db6c60e60b4fe0770201ba286cb228059",
        ),
    ):
        starts, heights = clocks.latest()
    new, h = carrot()
    starts.insert(0, new)
    heights.insert(0, h)
    starts = legacy.starts[:13] + starts
    jobs = [
        (
            42000000 + i * 3 + clocks.NAMES.index(name),
            pose,
            i + 13,
            0.0,
            True,
            0.0,
            "normal",
        )
        for i, (*_, pose, name) in enumerate(starts[13:])
    ]
    with (
        patch.object(legacy, "starts", starts),
        patch.object(clocks, "heights", heights),
        patch.object(
            bench.base.b.prior.b, "inputs", lambda jobs: clocks.inputs(jobs, starts)
        ),
    ):
        tasks = bench.base.b.prepare(jobs)
        data = []
        traj = {}
        a = legacy.actor
        for i, t in enumerate(tasks):
            r = bench.run((t, mat, None))
            data.append(r)
            times, x, q, width, gap = map(np.array, zip(*a.flow_samples))
            phase = np.asarray([p for p, _ in a.history])
            traj.update(
                {
                    f"{i}_{k}": v
                    for k, v in {
                        "t": times,
                        "x": x,
                        "q": q,
                        "width": width,
                        "gap": gap,
                        "phase": phase,
                    }.items()
                }
            )
            if i == 0:
                print(
                    tag,
                    "carrot",
                    *[
                        round(float(r[k]), 4)
                        for k in (
                            "extra",
                            "path",
                            "joint",
                            "pick",
                            "close_z",
                            "width",
                            "ok",
                        )
                    ],
                )
        np.savez_compressed(OUT / f"traces_{tag}.npz", **traj)
        save(f"replay_{tag}", data)
        bench.report(f"log_{tag}", data)


def group(name):
    if name == "random":
        return bench.cases(1800, 921461, 151500000)
    if name == "shift":
        return bench.shifted(410201, 152400000, 4)
    if name == "low":
        return bench.cases(600, 71223, 153300000, 1.0)
    if name == "edge":
        return bench.cases(900, 8753, 154800000)
    if name == "known":
        hit = bench.cases(6000, 177812, 118200000)
        return [hit[1570], hit[5185], bench.cases(1200, 803120, 122100000)[132]]


def evaluate(model, names):
    w = np.load(OUT / f"{model}.npz")["directness"]
    for tag, mat in [("r18", None), (model, w)]:
        replay(mat, tag)
    with bench.pool() as ex:
        for name in names:
            tasks = group(name)
            for tag, mat in [("r18", None), (model, w)]:
                key = f"{name}_{tag}"
                out = OUT / f"{key}_rows.json"
                if tag == "r18" and out.exists():
                    rows = json.loads(out.read_text())
                    assert [r["seed"] for r in rows] == [t[0][0] for t in tasks]
                else:
                    rows = bench.batch(ex, tasks, mat)
                    save(key + "_rows", rows)
                s = bench.report(key, rows)
                if s["hard"]:
                    print(key, s["hard"][:6], flush=True)
                if tag == "r18":
                    ref = rows
                else:
                    common = [i for i, r in enumerate(rows) if r["ok"] and ref[i]["ok"]]
                    if common:
                        for m, data in [("r18", ref), (model, rows)]:
                            bench.report(
                                name + "_paired_" + m, [data[i] for i in common]
                            )


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2:])
