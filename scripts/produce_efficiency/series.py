"""Run the full continuous MuJoCo RGB-D test with r18 and the r17d backbone."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.produce_separation import policy, series

from .policy import OUT, Efficient


class CameraActor(Efficient, series.CameraActor):
    def begin(self, selection, seed):
        self.weights18 = self.select.w["efficiency"]
        super().begin(selection, seed)


def pack(path):
    with np.load(path) as w, np.load(policy.OUT / "r17d.npz") as old:
        if not all(np.array_equal(old[k], w[k]) for k in old):
            raise ValueError("changed r17d layers")
    policy.load(policy.OUT / "r17d.npz")


if __name__ == "__main__":
    with np.load(OUT / "r18.npz") as w, np.load(policy.OUT / "r17d.npz") as old:
        np.savez(OUT / "continuous.npz", **dict(old), **dict(w))
    args = SimpleNamespace(model="continuous", seed=540240, count=30, bias=False)
    with (
        patch.object(series, "OUT", OUT),
        patch.object(series, "load", pack),
        patch.object(series, "CameraActor", CameraActor),
    ):
        series.run(args)
