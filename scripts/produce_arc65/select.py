"""Store the encoder closure tolerances selected in the mixed delay sweep."""

import numpy as np

from sim.piper_fast_grasp.produce_arc65 import OUT


def select():
    with np.load(OUT / "mat_best.npz") as f:
        w = f["theta"].copy()
        w[:2, 10, 2] = [0.30, 0.85]
        np.savez(OUT / "selected.npz", theta=w, sources=f["sources"])


if __name__ == "__main__":
    select()
