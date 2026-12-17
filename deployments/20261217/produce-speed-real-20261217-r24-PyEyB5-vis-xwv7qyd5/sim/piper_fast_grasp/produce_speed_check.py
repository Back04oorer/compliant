"""Run three measured-loop throws without ROS, CAN or a camera."""

import json
import sys
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np

from .produce_once import Lock
from .produce_once_check import SimFollower
from .produce_uplift import Uplift
from .produce_speed_real import toss
from .produce_vision import Track


class Bench(SimFollower):
    def read(self):
        row = super().read()
        row.joint_stamp = row.stamp
        return row

    def supply(self, name, index, placement=None):
        t = self.table
        if index:
            obj = t.d.joint(self.name + "_free")
            obj.qpos[:3] = [3.0, 2.0, -2.0]
            obj.qvel[:] = 0.0
            t.placements.clear()
            t.waiting = None
        if index or placement is not None:
            t.placements[name] = (
                np.array([-0.40, -0.025, 0.0]) if placement is None else placement
            )
            toss.Table.place(t, name)
            hold = self.hold if index else (t.home, 0.076)
            for _ in range(30):
                t.tick(*hold)
        self.lift = 0.0
        self.name = name
        body = t.d.body(name)
        pose = np.eye(4)
        pose[:3, :3] = body.xmat.reshape(3, 3)
        pose[:3, 3] = body.xpos
        self.track = Track(f"{name}-{index + 1}", pose, monotonic(), hits=2)
        return Lock(name, self.track)


def check():
    actor = Uplift()
    order = ("carrot", "banana", "lemon")
    sim = Bench(order[0])
    traces = []
    for i, name in enumerate(order):
        lock = sim.supply(name, i)
        offset = len(sim.targets)
        report = actor.execute(lock, sim.read, sim, monotonic, Event(), pace=False)
        result = sim.result()
        print("OFFLINE", report, result, flush=True)
        rows = sim.targets[offset:]
        if (
            not result["tray"]
            or result["lift_mm"] < 100
            or sim.events.count("hold") != i + 1
            or rows[0]["phase"] != ("transfer" if i else "approach")
        ):
            raise RuntimeError(result)
        traces.append(rows)
    return traces


if __name__ == "__main__":
    if len(sys.argv) == 2:
        from .produce_camera import calibration

        calibration()
        Path(sys.argv[1]).write_text(json.dumps(check(), allow_nan=False))
    else:
        check()
