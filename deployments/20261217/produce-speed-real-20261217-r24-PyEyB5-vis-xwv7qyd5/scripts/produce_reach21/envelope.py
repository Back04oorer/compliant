"""Union of the original footprint with the independently tested +Y strip."""

import numpy as np

EXTRA = (-0.48, -0.36, 0.135, 0.185)


def extension(xy):
    x0, x1, y0, y1 = EXTRA
    return bool(x0 <= xy[0] <= x1 and y0 < xy[1] <= y1)


def outline(left, y, right):
    x0, x1, y0, y1 = EXTRA
    return np.vstack(
        [
            np.column_stack([left, y]),
            [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [right, y[-1]], [right, y[0]]],
        ]
    )
