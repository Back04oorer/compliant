"""Free-running RGB-D replenishment test. Simulation only."""

import argparse
from unittest.mock import patch

from scripts.produce_smooth import series as old

from .policy import OUT, Continuous, load_head


class SimActor(Continuous, old.SimActor):
    def begin(self, selection, seed):
        self.flow_weights = self.select.w["flow"]
        super().begin(selection, seed)


def run(args):
    load_head(OUT / (args.model + ".npz"))
    with patch.object(old, "SimActor", SimActor), patch.object(old, "OUT", OUT):
        old.run(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", nargs="?", default="r13")
    cli.add_argument("--seed", type=int, default=540240)
    cli.add_argument("--count", type=int, default=30)
    run(cli.parse_args())
