"""Paired descent timing and sustained-cycle checks. All durations are physical time."""

import json
import sys
from hashlib import sha256

import numpy as np

from scripts.produce_coast22.separation import test_cases

from .bench import OUT, assess, b, batch, save, stats


def sequences():
    n = 360
    first = b.prepare(b.sample(n, 3099732, 291000000))
    second = b.sample(n, 3086213, 291300000)
    other = b.prepare([(seed, p, 1, *tail) for seed, p, _, *tail in second])
    np.random.default_rng(3021792).shuffle(other)
    return [[p, q] for p, q in zip(first, other, strict=True)]


def read(file):
    return json.loads((OUT / file).read_text())


def summary(old, new):
    assert all(
        a["seed"] == c["seed"] and a["profile"] == c["profile"]
        for a, c in zip(old, new, strict=True)
    )
    both = [
        i
        for i, (a, c) in enumerate(zip(old, new))
        if a["ok"] and c["ok"] and not (a["retries"] or c["retries"])
    ]
    data = {"assess": [assess(old), assess(new)], "pairs": len(both)}
    for k in (
        "reach",
        "free",
        "down",
        "close",
        "pick",
        "near",
        "peak",
        "min_z",
        "total",
        "tipjerk",
        "distance",
        "jerk",
        "work",
        "rise",
        "slow",
        "brake",
        "coast",
    ):

        def get(row, key=k):
            if key in row["timing"]:
                return row["timing"][key]
            if key in row:
                return row[key]
            return row["post"][key]

        data[k] = [np.mean([get(ls[i]) for i in both]) for ls in (old, new)]
    return data


def report(a, c, name):
    results = {"all": summary(a, c)}
    for n in ("banana", "carrot", "lemon", "middle", "recorded"):
        group = [
            [
                r
                for r in rs
                if (
                    r["name"] == n
                    or (n == "middle" and r["y"] > 0.135)
                    or r["profile"] == n
                )
            ]
            for rs in (a, c)
        ]
        results[n] = summary(*group)
    save(name + ".json", results)
    print(name, results["all"], flush=True)


def evaluate(mode, label, ex, w):
    if mode == "chain":
        rows = batch(ex, sequences(), w)
        save("chain_" + label + ".json", rows)
        print(
            "first",
            stats([r[0] for r in rows]),
            "second",
            stats([r[1] for r in rows if len(r) == 2]),
            flush=True,
        )
        if w is not None:
            old = read("chain_r22.json")
            for side in (old, rows):
                print("both", sum(len(r) == 2 and r[1]["ok"] for r in side), flush=True)
            mask = [
                i
                for i, (l, r) in enumerate(zip(old, rows, strict=True))
                if len(l) == len(r) == 2
            ]
            report(
                *[[rs[i][1] for i in mask] for rs in (old, rows)],
                "paired_chain_" + label,
            )
        return
    cases = (
        test_cases() if mode == "same" else b.prepare(b.sample(600, 194306, 321000000))
    )
    rows = batch(ex, cases, w)
    print(mode, label, stats(rows), flush=True)
    save(mode + "_" + label + ".json", rows)
    if w is not None:
        report(read(mode + "_r22.json"), rows, "paired_" + mode + "_" + label)


def export(model):
    with np.load(OUT / (model + ".npz")) as ck:
        np.savez(
            OUT / "r23.npz",
            w=ck["w"],
            epoch=ck["epoch"],
            parent=sha256((b.OUT / "r22.npz").read_bytes()).hexdigest(),
            hz=200,
            offline_only=True,
        )


def holdout():
    with np.load(OUT / "r23.npz") as package:
        w = package["w"]
        assert package["parent"] == sha256((b.OUT / "r22.npz").read_bytes()).hexdigest()
    tasks = b.prepare(b.sample(600, 222813, 327000000))
    rows = []
    with b.pool(12, "holdout") as pool:
        for name, model in (("r22", None), ("r23", w)):
            result = batch(pool, tasks, model)
            print(name, stats(result), flush=True)
            save("holdout_" + name + ".json", result)
            rows.append(result)
    report(*rows, "paired_holdout")


if __name__ == "__main__":
    if sys.argv[1:] == ["--holdout"]:
        holdout()
        sys.exit()
    label, model, *modes = sys.argv[1:]
    w = None if label == "r22" else np.load(OUT / (model + ".npz"))["w"]
    with b.pool(9, "holdout") as pool:
        for mode in modes:
            assert mode in ("same", "fresh", "chain")
            evaluate(mode, label, pool, w)
