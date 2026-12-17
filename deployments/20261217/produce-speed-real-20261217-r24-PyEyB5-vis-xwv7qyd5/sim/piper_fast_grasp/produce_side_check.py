"""R6 preflight. Exercise the operator loop with simulated feedback and holds."""

import json
import sys
from collections import deque
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import produce_demo
from .produce_side import BUDGET, NAMES, SPEED
from .produce_side_limits import check_position, check_speed
from .produce_side_real import LiveSide
from .produce_speed_check import Bench
from .produce_toss import FINGERS

POSES = ((-0.39, -0.035, 0.21), (-0.355, 0.055, 2.95), (-0.37, -0.038, -0.19))
SHAPES = {
    "banana": (0.90, 0.85, 0.50),
    "carrot": (1.0, 0.78, 0.65),
    "lemon": (1.0, 0.94, 0.72),
}
LOCK_Z = {"banana": 0.0242, "carrot": 0.0206, "lemon": 0.0291}


class SideBench(Bench):
    """Use the nominal training shapes and extend the table for first impact."""

    def __init__(self, limits):
        source = produce_demo.scene

        def extended():
            root = source()
            floor = root.find("worldbody/geom[@name='grasp_table']")
            floor.set("pos", "-.17 -.64 -.0205")
            floor.set("size", "1.25 1.22 .025")
            for name, scale in SHAPES.items():
                for mesh in root.findall("asset/mesh"):
                    if mesh.get("name", "").startswith(name):
                        mesh.set("scale", " ".join(map(str, scale)))
                body = root.find(f"worldbody/body[@name='{name}']")
                x, y, z = body.get("pos").split()
                body.set("pos", f"{x} {y} {0.0045 + (float(z) - 0.002) * scale[2]}")
            return root

        with patch.object(produce_demo, "scene", extended):
            super().__init__(NAMES[0])
        t = self.table
        for i, n in enumerate(t.names):
            if n.startswith("tray_"):
                t.m.geom_contype[i] = t.m.geom_conaffinity[i] = 0
        t.m.actuator_forcerange[:7] = np.stack([-BUDGET, BUDGET], axis=1)
        self.limits = limits
        self.history = deque(maxlen=25)
        self.monitor = False
        t.advance = self.advance

    def read(self):
        state = super().read()
        if self.history:
            state.qd = np.mean(self.history, axis=0).tolist()
        return state

    def advance(self):
        t = self.table
        for ms in range(5 if getattr(self, 'running', False) else 10):
            if getattr(self, 'running', False):
                self.drive(ms)
            mj.mj_step(t.m, t.d)
            v = t.d.qvel[t.vel]
            self.history.append(v)
            check_speed(v, "仿真")
            check_position(t.d.qpos[t.pos], "仿真", self.limits)
            if np.any(abs(t.d.qfrc_actuator[t.vel]) >= BUDGET - 1e-6):
                raise RuntimeError("仿真力矩触及预算")
            if not self.monitor:
                continue
            self.ratio = max(self.ratio, float(max(abs(v) / SPEED)))
            contacts, fault = t.contacts(self.name)
            if fault:
                raise RuntimeError(fault)
            xyz = t.d.body(self.name).xipos
            if self.origin is None:
                if contacts & FINGERS == FINGERS:
                    self.held_lift = max(self.held_lift, xyz[2] - self.z)
                if not contacts and self.held_lift > 0.035:
                    self.origin = xyz.copy()
                    self.released_at = t.d.time
                    self.rise = 0.0
                    self.v0 = t.d.body(self.name).cvel[3:].copy()
            elif self.impact is None:
                if contacts & FINGERS:
                    if t.d.time - self.released_at < 0.005:
                        self.origin = None
                    else:
                        raise RuntimeError("横抛离手后再次碰爪")
                elif contacts:
                    if "grasp_table" not in contacts:
                        raise RuntimeError(f"意外接触 {contacts}")
                    self.impact = xyz.copy()
                else:
                    self.rise = max(self.rise, xyz[2] - self.origin[2])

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
            raise RuntimeError(f"{name} 横抛未完成夹持、离手和首次落地")
        dx, dy, _ = self.impact - self.origin
        vx, vy, vz = self.v0
        angle = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
        print(
            "OFFLINE r6",
            name,
            len(rows),
            "targets",
            f"-Y {-dy * 100:.1f} cm, rise {self.rise * 100:.2f} cm, angle {angle:.1f} deg, peak {self.ratio:.1%}",
            flush=True,
        )
        if (
            dy > -0.30
            or vy >= 0
            or abs(dx) > -0.5 * dy
            or self.rise > 0.02
            or abs(angle) > 15
            or self.events.count("hold") != i + 1
            or rows[0]["phase"] != ("transfer" if i else "approach")
            or report["flow_ticks"] - report["open_tick"] != 34
        ):
            raise RuntimeError(f"{name} 横抛离线验证失败")
        return rows


def check():
    actor = LiveSide.trained()
    sim = SideBench(actor.limits)
    return [sim.trial(actor, i, name, POSES[i]) for i, name in enumerate(NAMES)]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        from .produce_camera import calibration

        calibration()
        Path(sys.argv[1]).write_text(json.dumps(check(), allow_nan=False))
    else:
        check()
