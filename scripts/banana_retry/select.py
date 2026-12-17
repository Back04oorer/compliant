"""Preserve the learned XY and aperture residuals, with a higher grasp after the desk-contact regression."""

import numpy as np

from .recording import OUT

if __name__ == "__main__":
    with np.load(OUT / "raw.npz") as src:
        v = src["residual_mm"].copy()
        # No added downward reach. Tested against 64052 and the legacy three-prop bench.
        v[2] = 0.5
        np.savez(OUT / "selected.npz", residual_mm=v, step=src["step"])
