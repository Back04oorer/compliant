"""One simulated RUN with FP on noisy synthetic RGB-D and asynchronous arrivals."""

import argparse
from unittest.mock import patch

from scripts.produce_flow.series import SimActor as Parent
from scripts.produce_smooth import series as pipeline

from .policy import OUT, Sweep, load


class SimActor(Sweep, Parent):
    def begin(self, selection, seed):
        self.sweep_weights = self.select.w["sweep"]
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
    cli.add_argument("model", nargs="?", default="r14c")
    cli.add_argument("--seed", type=int, default=540240)
    cli.add_argument("--count", type=int, default=30)
    run(cli.parse_args())
