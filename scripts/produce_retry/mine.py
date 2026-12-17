"""Mine natural retries on independent training seeds, keeping original poses."""

import json

from . import bench
from .policy import OUT


def mine():
    jobs = bench.suite("mine")
    _, p, z = bench.actions(jobs)
    ids = []
    with bench.pool(16) as ex:
        for i in range(0, len(jobs), 600):
            sl = slice(i, i + 600)
            rows = bench.batch(ex, jobs[sl], p[sl], z[sl])
            ids.extend(i + j for j, r in enumerate(rows) if r["recoveries"])
            (OUT / "training_retries.json").write_text(json.dumps(ids))
            print(i, len(ids), flush=True)


if __name__ == "__main__":
    mine()
