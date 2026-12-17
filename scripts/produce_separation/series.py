"""Offline RGB-D replay on the same continuous feed as r16d."""

import argparse
from unittest.mock import patch

from scripts.produce_retry import series

from .policy import OUT, Separate, load


class CameraActor(Separate, series.SimActor):
    def begin(self, selection, seed):
        self.weights17 = self.select.w["separation"]
        super().begin(selection, seed)


def run(args):
    with (
        patch.object(series, "OUT", OUT),
        patch.object(series, "SimActor", CameraActor),
        patch.object(series, "load", load),
    ):
        series.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--bias", action="store_true")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--seed", type=int, default=540240)
    run(p.parse_args())
