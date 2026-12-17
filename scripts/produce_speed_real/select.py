"""Freeze the feedback head and per-fruit residuals chosen on selection trials."""

import numpy as np

from sim.piper_fast_grasp.produce_direct import load
from sim.piper_fast_grasp.produce_speed_real import WEIGHTS

from .session import OUT


def select():
    model = load(OUT / "tracking/swing_080.npz")
    # Favor a clean release over additional height on the round prop.
    model["tracking_context"][3] *= 0.25
    # The high-response banana trials have more misses beyond the tray.
    # Blend back toward the original actor when lag is small.
    prior = load(WEIGHTS)
    delta = model["context"][0] - prior["context"][0]
    alpha = np.clip((np.arange(100) - 31) / 8, 0, 1)[:, None] * 0.58
    model["context"][0] -= alpha * delta
    model["tracking_context"][0] += alpha * delta
    return model


if __name__ == "__main__":
    np.savez(OUT / "selected.npz", **select())
