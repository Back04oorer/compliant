"""Run matched pairs using recorded holdout clocks and a fresh set of starts."""

import argparse
from hashlib import sha256

import numpy as np

from scripts.produce_coast22.evaluate import assess
from scripts.produce_dive23.evaluate import sequences

from . import bench as b


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export(name):
    original = b.d.b.OUT / "r22.npz"
    dive = b.d.OUT / "r23.npz"
    with np.load(original) as cp:
        snapshot = dict(cp)
    with np.load(b.OUT / f"{name}.npz") as cp:
        snapshot["w"] = cp["w"].copy()
    assert snapshot["offline_only"] and snapshot["delayed"] and snapshot["hz"] == 200
    np.savez(
        b.OUT / "r24.npz", **snapshot, coast_sha=digest(original), dive_sha=digest(dive)
    )


def run(args):
    if args.export:
        export(args.name)
        return
    if args.name == "r23":
        mat = b.BASE
    else:
        with np.load(b.OUT / f"{args.name}.npz") as cp:
            mat = cp["w"]
    bank = "train" if args.group == ["dev"] else "holdout"
    with b.d.b.pool(args.workers, bank) as ex:
        for group in args.group:
            if group == "repeat":
                tasks = sequences()
            elif group == "new":
                tasks = b.pairs(600, 780125, 342000000)
            elif group == "blind":
                tasks = b.pairs(600, 871954, 348000000)
            elif group == "single":
                tasks = b.d.b.prepare(b.d.b.sample(600, 320031, 341100000))
            elif group == "dev" and bank == "train":
                tasks = b.pairs(150, 451923, 339300000)
            else:
                raise ValueError(group)
            result = b.batch(ex, tasks, mat)
            rows = [[r] for r in result] if group == "single" else result
            b.save(f"{group}_{args.name}.json", rows)
            print(group, args.name, flush=True)
            for i in range(max(map(len, rows))):
                print(
                    "piece",
                    i + 1,
                    assess([r[i] for r in rows if len(r) > i]),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("group", nargs="*")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--export", action="store_true")
    run(parser.parse_args())
