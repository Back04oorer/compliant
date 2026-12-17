"""Retain first-stage descent and transfer only the reserve head from stage three."""

import numpy as np

from .policy import OUT


def combine(base, reserve):
    assert base.shape == (9, 12) and reserve.shape == (9, 20)
    return np.column_stack([base, reserve[:, 12:14]])


if __name__ == "__main__":
    with (
        np.load(OUT / "selected.npz") as base,
        np.load(OUT / "reserve_selected.npz") as reserve,
    ):
        data = dict(base)
        data["coef"] = combine(data["coef"], reserve["coef"])
    np.savez(OUT / "combined.npz", **data)
