"""Independent test of a smaller +Y extension with the same r21 head."""

import numpy as np

from scripts.produce_wrist.bounds import inside

from . import survey as s
from . import variant as v
from .evaluate import groups
from .obstacles import check


def middle(xy, yaw, center=None, half=None):
    x, y = xy
    return inside(np.asarray(xy), yaw, s.CENTER, s.HALF) or bool(
        np.isfinite(yaw) and -0.48 <= x <= -0.36 and 0.135 < y <= 0.185
    )


def sample():
    rng = np.random.default_rng(9719234)
    poses = rng.uniform([-0.48, 0.135, -np.pi], [-0.36, 0.185, np.pi], size=(1200, 3))
    return s.jobs(poses, 267300000, 951328)


def perimeter():
    points = [(x, 0.185) for x in np.linspace(-0.48, -0.36, 13)]
    points.extend((x, y) for x in (-0.48, -0.36) for y in (0.145, 0.155, 0.165, 0.175))
    poses = [
        [x, y, yaw]
        for x, y in points
        for yaw in np.linspace(-np.pi, np.pi, 6, endpoint=False)
        for _ in range(3)
    ]
    return s.jobs(poses, 268200000, 951329)


if __name__ == "__main__":
    from .report import breakdown

    with np.load(s.OUT / "selected.npz") as data:
        head = data["w"]
    core = [j for j in groups() if s.prior(j[1][:2])]
    for label, raw in [
        ("perimeter", perimeter()),
        ("middle", sample()),
        ("retained", core),
    ]:
        tasks = s.bench.base.base.b.prepare(raw)
        with v.pool() as ex:
            rows = list(ex.map(check, ((j, head, True, middle, False) for j in tasks)))
        v.save(label, rows)
        print(label, breakdown(rows), flush=True)
        print(
            "Min rim gap (capped at 50 mm)", min(r["rim_gap"] for r in rows), flush=True
        )
        print("Min J6 reserve", min(r["reserve"][5] for r in rows), flush=True)
        print(
            "Hard failures",
            [(r["seed"], r["fault"]) for r in rows if r["hard"]],
            flush=True,
        )
