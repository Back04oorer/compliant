"""Paired replay of the original eighteen r16d incidents at one millisecond."""

import argparse

from . import bench
from .policy import OUT, load
from .trace import dataset


def replay(name):
    rows, all_jobs = dataset("test")
    tasks = [
        job
        for r, job in zip(rows, all_jobs, strict=True)
        if r["recoveries"] and r["recontact"]
    ]
    assert len(tasks) == 18
    with bench.pool(5) as ex:
        runs = bench.batch(ex, tasks, weights=load(OUT / f"{name}.npz"), record=True)
    bench.write(f"{name}_impacts", runs)
    for r in runs:
        print(
            r["seed"],
            r["name"],
            r["ok"],
            r["recontact"],
            r["open_ms"],
            r["release_ms"],
            r["hit_ms"],
            r["contact_ms"],
            round(r["impulse"] * 1e3, 2),
            round(r["distance"], 2),
            flush=True,
        )
    bench.report(name, runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", default="r17", nargs="?")
    replay(**vars(p.parse_args()))
