"""MuJoCo + synthetic RGB-D FoundationPose with isolated-feed RUN semantics."""

import argparse
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from scripts.produce_probe import refill
from scripts.produce_wrist import evaluate as prev
from scripts.produce_wrist.bounds import inside
from scripts.produce_wrist.supply import Supply
from sim.piper_fast_grasp import (
    produce_probe,
    produce_probe_session,
    produce_recovery_loop,
    produce_speed_real,
)

from .policy import CENTER, HALF, OUT, Network, Smooth


def supported(xy, yaw, center=CENTER):
    return inside(xy, yaw, center, HALF)


class RunLoop(Supply, produce_probe_session.ProbeSession):
    def start(self, lock, now, go=False):
        # Do not supply the legacy restart key, even in a simulated empty zone.
        return super().start(lock, now, go=False)

    @staticmethod
    def describe(view, frames):
        return "等待稳定 FP 3D"


class SimActor(Smooth, prev.SimWrist):
    pass


class Series(prev.Series):
    def __init__(self, stack, models, tracker, profile, record, path):
        super().__init__(stack, models, tracker, profile, record, None)
        a = SimActor.trained()
        a.select = Network(path)
        a.coef = a.select.w.get("coef")
        a.trim = self.loop.actor.trim
        self.loop.actor = a
        self.loop.arm_run(self.clock())


def run(args):
    path = (
        OUT / (args.model + ".npz") if args.model != "r11b" else prev.OUT / "margin.npz"
    )
    with ExitStack() as stack:
        for mod, key, value in [
            (refill, "ProbeSession", RunLoop),
            (refill, "Series", lambda *a: Series(*a, path)),
            (refill, "RGBD", prev.Camera),
            (refill, "OUT", OUT),
            (produce_recovery_loop, "supported", supported),
            (produce_probe, "supported", supported),
            (produce_probe_session, "supported", supported),
            (prev, "supported", supported),
            (produce_speed_real, "supported", prev.supported_lock),
        ]:
            stack.enter_context(patch.object(mod, key, value))
        refill.run(
            SimpleNamespace(
                seed=args.seed,
                count=args.count,
                modes=["free"],
                profiles=["noisy"],
                tag=args.model,
                record=True,
            )
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--seed", type=int, default=540240)
    cli.add_argument("--count", type=int, default=30)
    run(cli.parse_args())
