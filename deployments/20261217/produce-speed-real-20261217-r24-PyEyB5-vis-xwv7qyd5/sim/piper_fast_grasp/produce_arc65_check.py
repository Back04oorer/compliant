"""Offline r7 preflight through the measured loop, contact model and holds."""

import json
import sys
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np

from .produce_arc65_real import LiveArc
from .produce_side import NAMES
from .produce_side_check import LOCK_Z, POSES, SideBench


class ArcBench(SideBench):
    def trial(self, actor, i, name, pose):
        t = self.table
        lock = self.supply(name, i, np.array(pose))
        # Lock.camera reports the pose in training-mesh coordinates.
        lock.track.pose[2, 3] = LOCK_Z[name]
        self.z = t.d.body(name).xipos[2]
        self.held_lift = self.ratio = 0.0
        self.origin = self.impact = None
        self.monitor = True
        start = len(self.targets)
        report = actor.execute(lock, self.read, self, monotonic, Event(), pace=False)
        for _ in range(45):
            t.tick(*self.hold)
        self.monitor = False
        rows = self.targets[start:]
        if self.impact is None or self.held_lift < 0.07:
            raise RuntimeError(f"{name} 低弧线未完成夹持、离手和首次落地")
        dx, dy, _ = self.impact - self.origin
        vx, vy, vz = self.v0
        angle = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
        print(
            "OFFLINE r7",
            name,
            len(rows),
            "targets",
            f"-Y {-dy * 100:.1f} cm, rise {self.rise * 100:.2f} cm, angle {angle:.1f} deg, peak {self.ratio:.1%}",
            flush=True,
        )
        if (
            not 0.55 <= -dy <= 0.75
            or vy >= 0
            or abs(dx) > -0.5 * dy
            or not 0.03 <= self.rise <= 0.11
            or vz <= 0
            or self.events.count("hold") != i + 1
            or rows[0]["phase"] != ("transfer" if i else "approach")
            or report["flow_ticks"] - report["open_tick"] != 34
        ):
            raise RuntimeError(f"{name} 低弧线离线验证失败")
        return rows


def check():
    actor = LiveArc.trained()
    sim = ArcBench(actor.limits)
    return [sim.trial(actor, i, name, POSES[i]) for i, name in enumerate(NAMES)]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        from .produce_camera import calibration

        calibration()
        Path(sys.argv[1]).write_text(json.dumps(check(), allow_nan=False))
    else:
        check()
