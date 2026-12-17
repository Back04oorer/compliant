"""Recorded continuous RGB-D run from one simulated RUN, with optional first-lock bias."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.produce_efficiency import series as prev
from scripts.produce_efficiency.policy import OUT as OLD
from scripts.produce_separation import policy as sep

from .policy import OUT, Directness


class CameraActor(Directness, prev.CameraActor):
    def begin(self, selection, seed):
        self.weights19 = self.select.w["directness"]
        super().begin(selection, seed)


def run(model, bias):
    with (
        np.load(OUT / f"{model}.npz") as w,
        np.load(OLD / "r18.npz") as eff,
        np.load(sep.OUT / "r17d.npz") as old,
    ):
        np.savez(OUT / f"fp_{model}.npz", **dict(old), **dict(eff), **dict(w))
    args = SimpleNamespace(model="fp_" + model, seed=540240, count=30, bias=bias)
    with (
        patch.object(prev.series, "OUT", OUT),
        patch.object(prev.series, "load", prev.pack),
        patch.object(prev.series, "CameraActor", CameraActor),
    ):
        prev.series.run(args)


if __name__ == "__main__":
    run(sys.argv[1], "--bias" in sys.argv)
