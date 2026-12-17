"""Shape-matched incident records. Use each sample's pre-integration pose."""

import argparse

import numpy as np

from . import bench
from .policy import OUT, load


def capture(model, group, seeds):
    bench.init()
    lookup = {task[0][0]: task for task in bench.suite(group)}
    for seed in seeds:
        job = lookup[seed]
        frames = {}
        for side, weights in enumerate((None, load(OUT / f"{model}.npz"))):
            r = bench.run((job, None, weights, "render"))
            record = r["samples"]
            rel = r["release_ms"]
            if rel is None or not rel:
                raise ValueError("no airborne segment")
            # mj_step integrates qpos after computing the contacts. The qpos
            # recorded at the previous step matches this contact sample.
            q = np.stack([sample["q"] for sample in record[:-1]])
            fingers = [len(s["contacts"]) for s in record[1:]]
            values = {
                "q": q,
                "contacts": fingers,
                "release": rel - 1,
                "hit": r["hit_ms"] - 1 if r["hit_ms"] is not None else -1,
                "width": [s["width"] for s in record[1:]],
                "pivot": record[rel]["xyz"],
                "axis": record[rel]["axis"],
                "name": r["name"],
                "distance": r["distance"],
                "impulse": r["impulse"],
                "ok": r["ok"],
            }
            frames.update({f"{side}_{k}": v for k, v in values.items()})
            print(
                side,
                seed,
                r["name"],
                rel,
                r["hit_ms"],
                r["ok"],
                round(r["distance"], 3),
            )
        shape = int(np.random.default_rng(seed).integers(6)) if job[0][3] else 0
        np.savez_compressed(OUT / f"replay_{model}_{seed}.npz", shape=shape, **frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("group")
    p.add_argument("seeds", nargs="+", type=int)
    capture(**vars(p.parse_args()))
