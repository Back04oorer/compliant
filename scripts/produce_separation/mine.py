"""Find natural recoveries from fresh, uniformly placed fruit for release training."""

from . import bench
from .policy import OUT, load

if __name__ == "__main__":
    jobs = bench.suite("pickup")
    w = load(OUT / "r17c.npz")
    rows = []
    with bench.pool(15) as ex:
        for start in range(0, len(jobs), 1000):
            data = bench.batch(ex, jobs[start : start + 1000], weights=w)
            rows.extend(row for row in data if row["recoveries"])
            bench.report(f"pickup {start}", rows)
            bench.write("pickup_r17c", rows)
