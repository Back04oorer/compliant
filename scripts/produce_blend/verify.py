"""Recheck changed rollouts. Run both full policies on fresh cases."""

import numpy as np

from . import bench
from .audit import compare, read, report, suite, summary, write
from .policy import OUT, check_base, load, project

PREVIOUS = ["latest", "history", "test", "retry", "grid", "dev", "random", "shake"]


def run():
    old = load(OUT / "r15b.npz")
    new = load(OUT / "r15c.npz")
    np.testing.assert_array_equal(old[:-1], new[:-1])
    prior = check_base()
    groups = ["extra", *PREVIOUS]
    with bench.pool(16) as ex:
        for group in groups:
            jobs = suite(group)
            x = bench.inputs(jobs)
            p = x @ prior
            actions = project(x, new)
            if group == "extra":
                rows = bench.batch(ex, jobs, p, actions)
                write("extra_r14c", bench.batch(ex, jobs, p, None))
            else:
                rows = read(group + "_r15b")
                if [r["seed"] for r in rows] != [j[0] for j in jobs]:
                    raise ValueError("seed mismatch")
                mask = np.array([r["name"] == "lemon" for r in rows])
                np.testing.assert_array_equal(project(x, old)[~mask], actions[~mask])
                sl = np.flatnonzero(mask)
                if len(sl):
                    for i, r in zip(
                        sl,
                        bench.batch(ex, [jobs[j] for j in sl], p[sl], actions[sl]),
                        strict=True,
                    ):
                        rows[i] = r
            write(group + "_r15c", rows)
            st = summary(rows)
            print(
                group,
                st["ok"],
                st["n"],
                st["faults"],
                st["hard"][:5],
                st["recontact"],
                st["deep"],
                st["drop"],
                st["distance"],
                st["guard"],
                flush=True,
            )
    d = report(groups, "r15c")
    for name in ("banana", "carrot", "lemon"):
        d["extra_" + name] = compare(
            *[
                [r for r in read("extra_" + model) if r["name"] == name]
                for model in ("r14c", "r15c")
            ]
        )
    write("report_r15c", d)


if __name__ == "__main__":
    run()
