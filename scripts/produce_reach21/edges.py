"""Region-stratified development set. Reacquisition gates are scoped to simulation."""

import numpy as np

from . import survey as s


def expanded(xy, yaw, center=None, half=None):
    x, y = xy
    return bool(
        np.isfinite(yaw)
        and -0.56 <= x <= -0.22
        and -0.215 <= y <= 0.215
        and np.hypot(x, y) <= 0.55
    )


def sample(n, seed, offset):
    g = np.random.default_rng(seed)
    poses = []
    for (x_lo, x_hi), (y_lo, y_hi) in [
        ((-0.54, -0.26), (0.135, 0.215)),
        ((-0.54, -0.26), (-0.215, -0.165)),
        ((-0.26, -0.22), (-0.165, 0.135)),
        ((-0.56, -0.26), (-0.165, 0.135)),
    ]:
        for _ in range(n):
            while True:
                x, y = g.uniform(x_lo, x_hi), g.uniform(y_lo, y_hi)
                if expanded((x, y), 0):
                    break
            poses.append([x, y, g.uniform(-np.pi, np.pi)])
    return s.jobs(poses, offset, seed + 16)


if __name__ == "__main__":
    s.evaluate(sample(600, 88529, 252000000), expanded, "edges")
