"""Synthetic RGB-D with the original 30 feed events and one simulated RUN."""

import argparse
from unittest.mock import patch

from scripts.produce_smooth import series as pipeline
from scripts.produce_sweep.series import SimActor as Parent

from .policy import OUT, Blend, load


class SimActor(Blend, Parent):
    def begin(self, selection, seed):
        self.blend_weights = self.select.w["blend"]
        super().begin(selection, seed)


def run(args):
    load(OUT / (args.model + ".npz"))
    with (
        patch.object(pipeline, "SimActor", SimActor),
        patch.object(pipeline, "OUT", OUT),
    ):
        pipeline.run(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", nargs="?", default="r15c")
    cli.add_argument("--seed", type=int, default=540240)
    cli.add_argument("--count", type=int, default=30)
    run(cli.parse_args())
