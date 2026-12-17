"""Independent random placements. Compare every natural retry, including lost locks."""

import numpy as np

from . import audit, bench
from .policy import OUT, load


def run():
    jobs = bench.prepare(
        bench.prior.b.cases(np.random.default_rng(177812), 6000, 118200000)
    )
    with bench.pool(14) as ex:
        rows = bench.batch(ex, jobs)
        bench.write("unseen_r16d", rows)
        bench.report("all r16d", rows)
        # The entire pickup is frozen. Include even retries without a swing.
        reference = [r for r in rows if r["recoveries"]]
        bench.report("retry r16d", reference)
        subset = [j for j, r in zip(jobs, rows, strict=True) if r["recoveries"]]
        result = {}
        for model in ("r17c", "r17d"):
            w = load(OUT / f"{model}.npz")
            runs = bench.batch(ex, subset, weights=w)
            bench.write(f"unseen_retries_{model}", runs)
            bench.report(f"retry {model}", runs)
            result[model] = audit.report("unseen_retries", reference, runs, model)
        bench.write("unseen_report", result)


if __name__ == "__main__":
    run()
