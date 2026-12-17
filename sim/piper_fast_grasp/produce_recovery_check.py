"""R9 device-free end-to-end control, vision and MIT receipt checks."""

import json
import sys
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .produce_recovery_real import LiveSession
from .produce_refeed_check import SCENE, RefeedBench
from .produce_side_check import LOCK_Z


def frame(table, names, bias=0.0):
    poses = {}
    for name in names:
        body = table.d.body(name)
        pose = np.eye(4)
        pose[:3, :3] = body.xmat.reshape(3, 3)
        pose[:3, 3] = [*body.xpos[:2], LOCK_Z[name]]
        pose[1, 3] += bias
        poses[name] = pose
    return SimpleNamespace(
        poses=poses,
        labels=dict.fromkeys(poses, "FP 3D"),
        count=dict.fromkeys(poses, 1),
        models=SimpleNamespace(support=dict.fromkeys(poses, 0.0)),
    )


def run(poses, mode="clean"):
    loop = LiveSession()
    actor = loop.actor
    sim = RefeedBench(actor.limits)
    sim.setup(poses)
    t = sim.table
    traces = []
    for i, name in enumerate(poses):
        for _ in range(4):
            lock = loop.observe(
                frame(t, list(poses)[i:], -0.091 if mode != "clean" else 0.0),
                monotonic(),
                monotonic(),
                actor.read_checked(sim.read),
            )
        if not loop.start(lock, monotonic(), go=i == 0) or name != lock.name:
            raise RuntimeError(f"未锁定 {name} {loop.reason}")
        sim.name = name
        sim.z = t.d.body(name).xipos[2]
        sim.held_lift = sim.ratio = 0.0
        sim.origin = sim.impact = None
        sim.monitor = True
        start = len(sim.targets)

        def bridge(op, **kw):
            reply = sim(op, **kw)
            if op == "target" and kw["phase"] == "observe" and kw["action_id"] % 4 == 0:
                names = [] if mode == "empty" else [sim.name]
                bias = -0.085 if mode == "double" and not actor.fresh else 0.0
                loop.vision.request.update(
                    frame(t, names, bias), monotonic(), monotonic()
                )
            return reply

        result = actor.execute(lock, sim.read, bridge, monotonic, Event(), pace=False)
        for _ in range(45):
            t.tick(*sim.hold)
        sim.monitor = False
        loop.completed(actor.held_at)
        rows = sim.targets[start:]
        if (
            not rows
            or sim.events[-1] != "hold"
            or rows[0]["phase"] != ("transfer" if i else "approach")
        ):
            raise RuntimeError("保持或连续接续失败")
        if mode == "empty":
            if (
                loop.auto
                or actor.status != "no_target"
                or any(row["phase"] == "swing" for row in rows)
            ):
                raise RuntimeError("目标消失后未暂停")
        else:
            if (
                actor.status != "swing"
                or sim.impact is None
                or sim.held_lift < 0.07
                or not loop.auto
            ):
                raise RuntimeError(f"抓抛未完成 {result}")
            if mode == "double" and (
                len(actor.fresh) != 2
                or rows[-1]["pose_time"] <= rows[0]["pose_time"]
                or rows[-1]["pose"][1][3] - rows[0]["pose"][1][3] < 0.06
            ):
                raise RuntimeError("没有使用两次新观测")
        print(
            "OFFLINE r9",
            name,
            mode,
            actor.status,
            len(actor.fresh),
            "reacquired",
            len(rows),
            "targets",
            round(sim.ratio, 3),
            flush=True,
        )
        traces.append(rows)
    loop.observe(frame(t, []), monotonic(), monotonic(), actor.read_checked(sim.read))
    if loop.auto:
        raise RuntimeError("空区未暂停")
    return traces


def check(expanded=True):
    traces = run(SCENE)
    for mode in ("double", "empty"):
        traces.extend(run({"carrot": (-0.41, 0.035, 0.0)}, mode))
    if expanded:
        from . import produce_recovery as p
        from .produce_speed_real import CENTER, HALF

        np.testing.assert_allclose(CENTER, p.CENTER)
        np.testing.assert_allclose(HALF, p.HALF)
        traces.extend(run({"lemon": (-0.495, -0.02, 0.0)}))
    return traces


if __name__ == "__main__":
    from .produce_camera import calibration

    calibration()
    Path(sys.argv[1]).write_text(json.dumps(check(), allow_nan=False))
