"""R11 vs R12: identical clock, initial joints, pose, physics and sensor disturbances."""

import argparse
import json
from collections import Counter
from itertools import product

import numpy as np

from scripts.produce_wrist.policy import CENTER, NAMES

from .bench import batch, cases, logs, pool, stats
from .policy import OUT, context


def suite(name):
    starts = logs()
    if name == "random":
        return cases(np.random.default_rng(144668), 900, offset=37350000)
    if name == "fresh":
        return cases(np.random.default_rng(77911), 600, offset=39000000)
    if name == "holdout":
        return cases(np.random.default_rng(91773), 900, offset=39750000)
    if name == "regression":
        regressions = []
        for key, indices in [
            ("fresh", [21, 294]),
            ("random", [36, 114, 159, 568]),
            ("grid", [1461, 1572, 1603]),
        ]:
            tasks = suite(key)
            regressions.extend(tasks[i] for i in indices)
        return regressions
    if name == "shake":
        return [
            (s, p, j, 0.55, True, 0.09, m)
            for s, p, j, *_, m in cases(
                np.random.default_rng(149953), 450, offset=37440000
            )
        ]
    if name == "recorded":
        return [
            (37500000 + 3 * i + NAMES.index(n), p, i, 0.0, True, 0.0, "normal")
            for i, (_, _, _, _, p, n) in enumerate(starts)
        ]
    if name == "retry":
        return [
            (37620000 + i, None, i % len(starts), 0.24, True, 0.0, m)
            for i, m in enumerate(["moved"] * 120 + ["double"] * 60 + ["absent"] * 60)
        ]
    if name != "grid":
        raise ValueError(name)
    grid = np.linspace(-0.15, 0.15, 5)
    rows = []
    for i, (x, y, a) in enumerate(product(grid, grid, range(-180, 180, 15))):
        xy = CENTER + [x, y]
        if np.linalg.norm(xy) > 0.55:
            xy[0] = -np.sqrt(0.55**2 - xy[1] ** 2)
        for k in range(3):
            rows.append(
                (
                    37110000 + 3 * i + k,
                    [*xy, np.deg2rad(a)],
                    (7 * i + 3 * k) % len(starts),
                    0.18,
                    True,
                    0.0,
                    "normal",
                )
            )
    return rows


def coefficients(jobs, path):
    if path == "r11b":
        return [None] * len(jobs)
    from scripts.produce_recovery.episodes import situation

    coef = np.load(OUT / (path + ".npz"))["coef"]
    starts = logs()
    result = []
    for seed, p, i, _, _, _, mode in jobs:
        if p is None:
            p = situation(seed, mode, CENTER)[0]
        result.append(context(NAMES[seed % 3], p, starts[i][3]) @ coef)
    return result


def summary(rows):
    d = stats(rows)
    d.update(
        failures=dict(Counter(r["fault"] for r in rows if r["fault"])),
        statuses=dict(Counter(r["status"] for r in rows)),
        success={n: sum(r["ok"] for r in rows if r["name"] == n) for n in NAMES},
        arc=sum(r["arc"] for r in rows),
        p95transition=float(np.percentile([r["transition"] for r in rows], 95)),
        peak_by_axis=np.max([r["peak"] for r in rows], axis=0).tolist(),
        torque_by_axis=np.max([r["forces"] for r in rows], axis=0).tolist(),
        raw=max(r["raw"] for r in rows),
    )
    return d


def compare(a, b):
    assert len(a) == len(b) and all(x["seed"] == y["seed"] for x, y in zip(a, b))
    idx = [i for i, (x, y) in enumerate(zip(a, b)) if x["ok"] and y["ok"]]
    both = [[rows[i] for i in idx] for rows in [a, b]]
    return (
        {"overlap": len(idx), "old": stats(both[0]), "new": stats(both[1])}
        if idx
        else {}
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--models", nargs="+", default=["r11b", "r12"])
    cli.add_argument("--workers", type=int, default=16)
    cli.add_argument("--recompute", action="store_true")
    args = cli.parse_args()
    with pool(args.workers) as ex:
        for group in args.groups:
            jobs = suite(group)
            records = {}
            data = {}
            for model in args.models:
                path = OUT / f"{group}_{model}.json"
                rows = None
                if model == "r11b" and path.exists() and not args.recompute:
                    old = json.loads(path.read_text())
                    if "velocity_rmse" in old[0] and [r["seed"] for r in old] == [
                        j[0] for j in jobs
                    ]:
                        rows = old
                if rows is None:
                    rows = batch(ex, jobs, coefficients(jobs, model))
                    path.write_text(json.dumps(rows))
                records[model] = rows
                data[model] = summary(rows)
                print(group, model, stats(rows), data[model]["failures"], flush=True)
                if "r11b" in records and model != "r11b":
                    data[model]["paired"] = compare(records["r11b"], rows)
            (OUT / f"{group}_summary.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
