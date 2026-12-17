"""Counterfactual kinematic replay of the logged arm. Only fruit dynamics are inferred."""

import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator

from sim.piper_fast_grasp import produce_demo
from sim.piper_fast_grasp.produce_toss import FINGERS, Table

OUT = Path("outputs/banana_retry")
SCENE = produce_demo.scene


def record():
    return [
        r
        for line in (OUT / "163635.jsonl").read_text().splitlines()
        if (r := json.loads(line))["event"] == "target_accepted"
    ]


def model(cls=Table, shape=(0.90, 0.85, 0.50), floor=0.0045, *, name="banana"):
    def scene():
        root = SCENE()
        for mesh in root.findall("asset/mesh"):
            if mesh.get("name", "").startswith(name):
                mesh.set("scale", " ".join(map(str, shape)))
        table = root.find("worldbody/geom[@name='grasp_table']")
        table.set("pos", f"-.17 -.08 {floor - 0.025}")
        body = root.find(f"worldbody/body[@name='{name}']")
        radius = float(body.get("pos").split()[2]) - 0.002
        body.set("pos", f"-.41 -.07 {floor + radius * shape[2]}")
        return root

    with patch.object(produce_demo, "scene", scene):
        t = cls()
    t.m.geom("shared_mat").pos[2] = floor + 0.0001
    return t


def trajectory(rows, timebase="joint"):
    fb = [r["feedback"] for r in rows]
    if timebase == "joint":
        stamps = np.array([r["joint_stamp"] for r in fb])
        measured = np.array([[*r["q"], r["width"]] for r in fb])
    else:
        stamps = np.array([r["monotonic"] for r in rows])
        measured = np.array([[*r["q_in"], r["width_in"]] for r in rows])
    stamps -= stamps[0]
    keep = np.r_[np.diff(stamps) > 0, True]
    times = np.arange(0, stamps[-1], 0.001)
    v = PchipInterpolator(stamps[keep], measured[keep])(times)
    return stamps, times, v


def place(t, xy, yaw, q, w, name="banana"):
    mj.mj_resetData(t.m, t.d)
    for i, n in enumerate(n for n in ("banana", "carrot", "lemon") if n != name):
        t.d.joint(n + "_free").qpos[:3] = [2.0 + i, 2.0, -2.0]
    t.placements = {name: [*xy, yaw]}
    Table.place(t, name)
    t.d.qpos[t.pos] = t.d.ctrl[:7] = q
    t.d.qpos[t.fingers] = t.d.ctrl[7:] = [w / 2, -w / 2]
    mj.mj_step(t.m, t.d, nstep=160)
    return t.d.body(name).xipos[2]


def lock(rows):
    p = np.array(rows[0]["pose"])
    return p[:2, 3], np.arctan2(p[1, 0], p[0, 0])


def replay(
    t, rows, *, timebase="joint", shift=0.0, tighten=0.0, bias=(0.0, 0.0), capture=None
):
    stamps, times, v = trajectory(rows, timebase)
    swing = next(i for i, r in enumerate(rows) if r["phase"] == "swing")
    start = stamps[swing]
    xy, yaw = lock(rows)
    name = rows[0]["fruit"]
    z0 = place(t, xy + bias, yaw, v[0, :7], v[0, 7], name)
    wid = np.interp(times + shift, times, v[:, 7]) - tighten * np.interp(
        times - start, [-0.35, -0.07, 0.22, 0.41], [0, 1, 1, 0]
    )
    q = np.column_stack([v[:, :7], wid / 2, -wid / 2])
    qd = np.gradient(q, axis=0) * 1000
    pos = np.r_[t.pos, t.fingers]
    vel = t.m.jnt_dofadr[t.m.actuator_trnid[:, 0]]
    touches = []
    for k, stamp in enumerate(times):
        t.d.qpos[pos], t.d.qvel[vel], t.d.ctrl[:] = q[k], qd[k], q[k]
        mj.mj_step(t.m, t.d)
        names, _ = t.contacts(name, check_robot=False)
        z = t.d.body(name).xipos[2]
        touches.append(
            [
                stamp - start,
                z - z0,
                len(names & FINGERS),
                wid[k],
                t.d.site_xpos[t.tip, 2],
            ]
        )
        if capture and k % 10 == 0:
            capture(t, touches[-1])
    r = np.array(touches)
    two = r[r[:, 2] == 2, 0]
    return {
        "lift_mm": round(float(r[:, 1].max() * 1e3), 2),
        "one_ms": int(sum(r[:, 2] == 1)),
        "both_ms": len(two),
        "first_ms": round(1000 * two[0]) if len(two) else None,
        "at_lift_mm": round(float(r[np.argmin(abs(r[:, 0])), 3] * 1e3), 2),
    }


if __name__ == "__main__":
    rows = record()
    for shape in [
        (1, 1, 1),
        (1, 1, 0.5),
        (0.9, 0.95, 0.55),
        (0.9, 0.9, 0.50),
        (0.9, 0.85, 0.50),
        (0.9, 0.8, 0.5),
    ]:
        t = model(shape=shape)
        for delta in (0, 0.004, 0.008):
            print(shape, delta, replay(t, rows, tighten=delta))
