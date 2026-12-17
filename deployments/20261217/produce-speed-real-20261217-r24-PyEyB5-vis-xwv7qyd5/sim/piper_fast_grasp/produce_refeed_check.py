"""R8 automatic pick, empty-grasp retry and empty-zone latch, without devices."""

import json
import sys
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .produce_pick_loop import PickLoop
from .produce_refeed import LiveRefeed
from .produce_rhythm import CENTER, HALF
from .produce_side import NAMES
from .produce_side_check import LOCK_Z, SideBench
from .produce_toss import Table

SCENE = {
    "lemon": (-0.37, -0.14, 0.0),
    "carrot": (-0.38, -0.031, 0.0),
    "banana": (-0.39, 0.101, 0.0),
}


class RefeedBench(SideBench):
    strict = True

    def setup_monitor(self):
        t = self.table
        existing = t.contacts

        def contacts(name):
            touched, fault = existing(name)
            for other in NAMES:
                if other != name and not self.parts[other].isdisjoint(touched):
                    in_receiving_area = (
                        self.origin is not None
                        and max(t.d.body(k).xipos[1] for k in (name, other)) < -0.45
                    )
                    raise RuntimeError(
                        "落区接触前一件" if in_receiving_area else "碰到其他水果"
                    )
            return touched, fault

        self.parts = {n: {t.names[g] for g in t.parts[n]} for n in NAMES}
        t.contacts = contacts

    def read(self):
        state = super().read()
        state.effort = float(self.table.d.actuator_force[7])
        return state

    def setup(self, poses):
        self.setup_monitor()
        t = self.table
        for name in NAMES:
            if name in poses:
                t.placements[name] = np.array(poses[name])
                Table.place(t, name)
            else:
                obj = t.d.joint(name + "_free")
                obj.qpos[:3] = [3.0, 2.0, -2.0]
                obj.qvel[:] = 0
        for _ in range(45):
            t.tick(t.home, 0.076)

    def see(self, loop):
        poses = {}
        for name in NAMES:
            body = self.table.d.body(name)
            if (
                not np.all(abs(body.xpos[:2] - CENTER) <= HALF)
                or not 0.005 < body.xpos[2] < 0.075
            ):
                continue
            mat = np.eye(4)
            mat[:3, :3] = body.xmat.reshape(3, 3)
            mat[:2, 3] = body.xpos[:2]
            mat[2, 3] = LOCK_Z[name]
            poses[name] = mat
        view = SimpleNamespace(
            labels=dict.fromkeys(poses, "FP 3D"),
            count=dict.fromkeys(poses, 1),
            poses=poses,
            models=SimpleNamespace(support=dict.fromkeys(poses, 0.0)),
        )
        for _ in range(3):
            loop.observe(view, monotonic(), monotonic(), True)

    def run_pick(self, actor, loop, choice):
        lock, actor.retry = choice
        name = self.name = lock.name
        self.track = lock.track
        self.lift = self.held_lift = self.ratio = 0.0
        t = self.table
        self.z = t.d.body(name).xipos[2]
        self.origin = self.impact = None
        self.monitor = True
        start = len(self.targets)
        report = actor.execute(lock, self.read, self, monotonic, Event(), pace=False)
        for _ in range(45):
            t.tick(*self.hold)
        self.monitor = False
        loop.completed(report, actor.held_at)
        rows = self.targets[start:]
        assert self.events[-1] == "hold" and rows[0]["phase"] == (
            "transfer" if start else "approach"
        )
        if report["outcome"] == "miss":
            if any(row["phase"] == "swing" for row in rows) or actor.tip_z < 0.135:
                raise RuntimeError("漏抓后未正确退出")
            if self.strict:
                print(
                    "OFFLINE r8",
                    name,
                    len(rows),
                    "NG | reopen and lift",
                    report["why"],
                    flush=True,
                )
        else:
            if (
                self.impact is None
                or self.held_lift < 0.07
                or report["flow_ticks"] - report["open_tick"] != 34
            ):
                raise RuntimeError(f"{name} 夹持、离手或随挥失败")
            dx, dy, _ = self.impact - self.origin
            if self.strict:
                print(
                    "OFFLINE r8",
                    name,
                    len(rows),
                    "RETRY" if actor.retry else "PICK",
                    f"-Y {-dy * 100:.1f} cm, rise {self.rise * 100:.2f} cm, peak {self.ratio:.1%}",
                    flush=True,
                )
            if self.strict and not (
                0.55 <= -dy <= 0.75
                and abs(dx) < -0.5 * dy
                and self.v0[1] < 0
                and self.v0[2] > 0
                and 0.03 <= self.rise <= 0.11
            ):
                raise RuntimeError(f"{name} 低弧线自检失败")
        return report, rows


def check():
    groups = []
    for miss in (False, True):
        actor = LiveRefeed.trained()
        sim = RefeedBench(actor.limits)
        loop = PickLoop()
        sim.setup({"carrot": (-0.37, -0.053, 0.0)} if miss else SCENE)
        for i in range(2 if miss else 3):
            sim.see(loop)
            choice = loop.take(i == 0, monotonic())
            if not choice or choice[1] != (miss and i == 1):
                raise RuntimeError(f"循环触发错误 {i} {loop.status}")
            if miss and not i:
                # Prop moved after lock. Reacquisition must use its new position.
                t = sim.table
                t.placements["carrot"] = np.array([-0.37, 0.043, 0.0])
                Table.place(t, "carrot")
            if miss and i and choice[0].track.pose[1, 3] < 0.03:
                raise RuntimeError("重用了移动前的抓点")
            result, rows = sim.run_pick(actor, loop, choice)
            if (result["outcome"] == "miss") != (miss and not i):
                raise RuntimeError("漏抓判定错误")
            groups.append(rows)
        sim.see(loop)
        if loop.auto or loop.take(False, monotonic()) is not None:
            raise RuntimeError("空区未暂停")
    return groups


if __name__ == "__main__":
    if len(sys.argv) == 2:
        from .produce_camera import calibration

        calibration()
        Path(sys.argv[1]).write_text(json.dumps(check(), allow_nan=False))
    else:
        check()
