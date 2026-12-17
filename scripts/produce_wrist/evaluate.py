"""Isolated r11 evaluation. No device entry point or changes to r10 on disk."""

import argparse
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.produce_probe import refill
from sim.piper_fast_grasp import produce_probe, produce_speed_real
from sim.piper_fast_grasp import produce_probe_session as session
from sim.piper_fast_grasp import produce_recovery_loop as loop

from .policy import CENTER, HALF, OUT, Network, Wrist


def supported(xy, yaw, center=CENTER):
    return (
        np.isfinite(yaw)
        and np.all(np.isfinite(xy))
        and np.all(abs(xy - center) <= HALF + 1.0e-8)
    )


def supported_lock(lock):
    return (
        np.isfinite(lock.track.pose).all()
        and np.isfinite(lock.dz)
        and supported(*loop.Recovery.xy_yaw(lock))
    )


class SimWrist(Wrist, session.MeasuredProbe):
    pass


class Camera(refill.RGBD):
    def poll(self):
        result = super().poll()
        if result is None:
            return None
        stamp, raw = result
        # Single-item benchmark. Keep original IDs, poses and timestamps. A
        # silhouette extending past the center ROI is metadata, not an occlusion.
        labels = {n: s.replace("  EDGE", "") for n, s in raw.labels.items()}
        return stamp, SimpleNamespace(**{**vars(raw), "labels": labels})


class Series(refill.Series):
    def __init__(self, stack, models, tracker, profile, record, network):
        super().__init__(stack, models, tracker, profile, record)
        if network is not None:
            actor = SimWrist.trained()
            actor.select = network
            actor.trim = self.loop.actor.trim
            actor.peak = 0.0
            self.loop.actor = actor

    def rpc(self, op, **kw):
        if op == "target":
            a = self.loop.actor
            if self.angle is None:
                self.angle = float(np.degrees(a.angle))
            if kw["phase"] == "close":
                rot = self.t.d.site_xmat[self.t.tip].reshape(3, 3)
                self.measured = float(np.degrees(np.arctan2(-rot[1, 0], -rot[0, 0])))
        return super().rpc(op, **kw)

    def trial(self, *args):
        self.angle = self.measured = None
        row = super().trial(*args)
        row["action_deg"] = self.angle
        row["gripper_deg"] = self.measured
        row["margin_mm"] = float(1000 * np.min(HALF - abs(row["xy"] - CENTER)))
        return row


@contextmanager
def experiment(net):
    # Local simulation process only. Reuse the frozen 100 Hz loop unchanged.
    with ExitStack() as stack:
        for mod, key, value in [
            (refill, "Series", lambda *args: Series(*args, net)),
            (refill, "OUT", OUT),
            (refill, "RGBD", Camera),
            (loop, "supported", supported),
            (produce_probe, "supported", supported),
            (session, "supported", supported),
            (produce_speed_real, "supported", supported_lock),
        ]:
            stack.enter_context(patch.object(mod, key, value))
        yield


def run(args):
    network = None if args.ablation else Network(OUT / args.checkpoint)
    with experiment(network):
        refill.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=217830)
    parser.add_argument("--tag", default="first")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--checkpoint", default="margin.npz")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["free"])
    parser.add_argument("--profiles", nargs="+", default=["noisy"])
    parser.add_argument("--record", action="store_true")
    run(parser.parse_args())
