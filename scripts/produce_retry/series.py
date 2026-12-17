"""Noisy simulated FP feed. Optionally corrupt only the first lock per item."""

import argparse
from dataclasses import replace
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from scripts.produce_blend.series import SimActor as Parent
from scripts.produce_blend.series import pipeline
from sim.piper_fast_grasp.produce_recovery import CENTER, OPEN

from .metrics import camera, fraction
from .policy import BASE, OUT, Recovery, check_base, load


def displaced(lock):
    xyz, yaw = lock.track.xyza()
    d = 0.092 * np.array([-np.sin(yaw), np.cos(yaw)])
    for delta in sorted([d, -d], key=lambda v: np.linalg.norm(xyz[:2] + v - CENTER)):
        if pipeline.supported(xyz[:2] + delta, yaw):
            pose = lock.track.pose.copy()
            pose[:2, 3] += delta
            return replace(lock, track=replace(lock.track, pose=pose))
    return lock


class SimActor(Recovery, Parent):
    bias_first = False

    def execute(self, lock, *args, **kwargs):
        target = displaced(lock) if self.bias_first else lock
        self.offset = (target.track.pose[:2, 3] - lock.track.pose[:2, 3]).tolist()
        return super().execute(target, *args, **kwargs)

    def begin(self, selection, seed):
        self.recovery_weights = self.select.w.get("recover")
        super().begin(selection, seed)


class Series(pipeline.Series):
    records = None

    def rpc(self, op, **kw):
        if op != "target" or kw["phase"] != "observe":
            return super().rpc(op, **kw)

        def track():
            reply = original()
            if reply is not None:
                stamp, view = reply
                self.observed.append(
                    {
                        "t": round(stamp - self.start, 4),
                        "labels": view.labels.copy(),
                        "xy": {
                            k: m[:2, 3].tolist()
                            for k, m in view.poses.items()
                            if m is not None
                        },
                    }
                )
            return reply

        original = self.camera.poll
        with patch.object(self.camera, "poll", track):
            return super().rpc(op, **kw)

    def trial(self, *args):
        a = self.loop.actor
        a.offset = None
        self.observed = []
        row = super().trial(*args)
        row["retry_views"] = self.observed
        row["initial_bias_m"] = a.offset
        if a.offset is not None:
            row["opens"] = sum(int(z[2] == OPEN) for z in a.probes)
            row["fresh_locks"] = len(a.fresh)
            row["fresh"] = a.fresh
        self.records.append(row)
        s = camera(self.records)
        if row.get("opens"):
            print(
                "累计重抓后完成",
                fraction(s["retry_ok"], s["retry_cases"]),
                "重抓动作次数",
                s["retry_attempts"],
                flush=True,
            )
        return row


def run(args):
    OUT.mkdir(exist_ok=True, parents=True)
    src = BASE if args.model == "r15c" else OUT / f"{args.model}.npz"
    if src == BASE:
        check_base()
    else:
        load(src)
    args.model += "_offset" if args.bias else "_natural"
    copyfile(src, OUT / f"{args.model}.npz")
    with (
        patch.object(pipeline, "SimActor", SimActor),
        patch.object(SimActor, "bias_first", args.bias),
        patch.object(pipeline, "Series", Series),
        patch.object(Series, "records", []),
        patch.object(pipeline, "OUT", OUT),
    ):
        pipeline.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="r16")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=540240)
    parser.add_argument("--bias", action="store_true")
    run(parser.parse_args())
