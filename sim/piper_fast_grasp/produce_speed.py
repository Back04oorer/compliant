"""Simulation-only 100 Hz PPO with a velocity-dependent action envelope."""

from pathlib import Path

import numpy as np

from .produce_continuous import fast
from .produce_relay import Relay

BASE = Path("outputs/produce_wrist/relay5/selected.npz")
OUT = Path("outputs/produce_speed")


def posture(q):
    """Softly condition the learned residual on elbow extension at closure."""
    extended = np.clip((1.40 - q[3]) / 0.19, 0.0, 1.0)
    folded = np.clip((q[3] - 1.88) / 0.16, 0.0, 1.0)
    return np.array([1.0 - extended - folded, extended, folded])


def edge_features(q):
    # Continuous features for an extended elbow or strongly rotated wrist.
    return np.clip([(1.23 - q[3]) / 0.14, (-q[4] - 0.46) / 0.25], 0.0, 1.0)


def condition(head, q, group):
    # Immutable base weights: a new throw never accumulates the previous offset.
    out = {
        **head,
        "context": head["context"]
        + np.tensordot(posture(q).astype(np.float32), head["posture"], axes=1),
    }
    if "modulation" in head:
        weights = edge_features(q)
        out["0.bias"] = head["0.bias"] + (
            weights @ head["modulation"][:, group]
        ).astype(np.float32)
    return out


class SpeedEnvelope:
    def pd_target(self, phase, q, gap):
        q = super().pd_target(phase, q, gap)
        v = self.d.qvel[self.vel]
        speed = np.abs(v)
        if speed.max() <= 3.6:
            return q
        # Reduce only commands driving the joint further in its current direction.
        # The PD damping stays active. Never modify actual joint state or samples.
        actual = self.d.qpos[self.pos]
        delta = q - actual
        gain = np.clip((fast.MAX_SPEED - 0.55 - speed) / 0.85, 0.0, 1.0)
        changed = (speed > 3.6) & (delta * v > 0.0)
        if changed.any():
            self.attenuated += 1
            q = np.where(changed, actual + gain * delta, q)
        return q


class SpeedRelay(SpeedEnvelope, Relay):
    def __init__(self, seed, weights):
        super().__init__(seed, weights)
        self.base = self.head
        self.attenuated = 0
        self.peaks = np.zeros(7)

    def advance(self):
        try:
            super().advance()
        finally:
            self.peaks = np.maximum(self.peaks, np.max(np.abs(self.speeds), axis=0))

    def pick_throw(self, name, params):
        # Reuse the original grasp and the same handover into the next target.
        commands = super().pick_throw(name, params)
        for _ in range(51):
            yield next(commands)
        self.head = condition(self.base, self.d.qpos[self.pos], self.group)
        yield from commands


def main():
    import argparse
    import json
    from contextlib import ExitStack
    from dataclasses import asdict

    from .produce_relay import Feeder, ppo, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=OUT / "edges" / "selected.npz")
    parser.add_argument("--seed", type=int, default=850011)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--sequence", nargs="+", choices=ppo.NAMES, default=ppo.NAMES)
    parser.add_argument("--fp", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--view", action="store_true")
    output.add_argument("--video", type=Path)
    args = parser.parse_args()
    if (
        args.count < 0
        or (args.manual and not args.view)
        or (args.video and not args.count)
    ):
        parser.error(
            "Manual supply needs --view. Recording requires a finite positive count."
        )
    table = SpeedRelay(args.seed, args.weights)
    feed = Feeder(args.sequence, args.count, args.manual)
    with ExitStack() as stack:
        if args.fp:
            from .produce_relay_view import connect

            connect(table, stack)
        frame = None
        if args.video:
            from .produce_relay_view import recording

            frame = recording(table, stack, args.video)
        if args.view:
            from .produce_continuous_view import display

            frame = stack.enter_context(display(table, feed, None))
        try:
            for item in run(table, feed, frame):
                print(json.dumps(asdict(item)), flush=True)
        finally:
            print(
                json.dumps(
                    {
                        "peak_rad_s": table.peaks.tolist(),
                        "ticks": table.clock,
                        "attenuated": table.attenuated,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
