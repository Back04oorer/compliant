"""Closed-loop rollout. Every action is scored with MuJoCo object dynamics."""

from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np

from scripts.banana_retry.recording import SCENE, place
from scripts.produce_speed_real.compare import SHAPE
from sim.piper_fast_grasp import produce_demo
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_rhythm import CENTER, HALF
from sim.piper_fast_grasp.produce_side import BUDGET, SPEED, Side
from sim.piper_fast_grasp.produce_toss import FINGERS, Table
from sim.piper_fast_grasp.produce_vision import Track

FLOOR = 0.0045
# Height of the observation in training mesh coordinates, from the r5 logs.
Z = {"banana": 0.0242, "carrot": 0.0206, "lemon": 0.0291}
FIELDS = (
    "body_mass",
    "body_inertia",
    "geom_friction",
    "dof_armature",
    "dof_damping",
    "dof_frictionloss",
    "actuator_gainprm",
    "actuator_biasprm",
)


def scene(name, shape, tray=False):
    def create():
        root = SCENE()
        for mesh in root.findall("asset/mesh"):
            if mesh.get("name", "").startswith(name):
                mesh.set("scale", " ".join(map(str, shape)))
        world = root.find("worldbody")
        floor = world.find("geom[@name='grasp_table']")
        floor.set("pos", f"-.17 -.64 {FLOOR - 0.025}")
        floor.set("size", "1.25 1.22 .025")
        body = world.find(f"body[@name='{name}']")
        radius = float(body.get("pos").split()[2]) - 0.002
        body.set("pos", f"-.41 -.07 {FLOOR + radius * shape[2]}")
        return root

    with patch.object(produce_demo, "scene", create):
        t = Table()
    m = t.m
    if not tray:
        for i, n in enumerate(t.names):
            if n.startswith("tray_"):
                m.geom_contype[i] = m.geom_conaffinity[i] = 0
                m.geom_rgba[i, 3] = 0.0
    m.geom("shared_mat").pos[2] = FLOOR + 0.0001
    m.actuator_forcerange[:7] = np.stack([-BUDGET, BUDGET], axis=1)
    t.original = {n: getattr(m, n).copy() for n in FIELDS}
    return t


def domain(t, name, rng, strength):
    m = t.m
    for n, value in t.original.items():
        getattr(m, n)[:] = value

    def factor(scale, n=None):
        return 1 + rng.uniform(-scale, scale, n) * strength

    b = m.body(name).id
    mass = factor(0.5)
    m.body_mass[b] *= mass
    m.body_inertia[b] *= mass
    m.geom_friction[list(t.parts[name])] *= factor(0.4)
    m.geom_friction[[m.geom(n).id for n in FINGERS]] *= factor(0.33)
    m.geom_friction[m.geom("grasp_table").id] *= factor(0.32)
    m.dof_armature[t.vel] *= factor(0.14, 7)
    m.dof_frictionloss[t.vel] *= factor(0.28, 7)
    m.dof_damping[t.vel] *= factor(0.42, 7)
    m.dof_damping[t.vel] += (
        rng.uniform(0, 0.24) * strength * (-t.original["actuator_biasprm"][:7, 2])
    )
    gain = np.r_[factor(0.10, 7), np.repeat(factor(0.20), 2)]
    m.actuator_gainprm[:, 0] *= gain
    m.actuator_biasprm[:, 1:3] *= gain[:, None]
    m.actuator_biasprm[:7, 2] *= factor(0.045, 7)
    m.actuator_biasprm[7:, 2] *= factor(0.35)
    mj.mj_setConst(m, t.d)
    return round(rng.uniform(0, 7) * strength), round(
        25 + rng.uniform(-8, 12) * strength
    )


class Bench:
    def __init__(self):
        self.a = Side()
        self.models = {}

    def run(
        self,
        name,
        seed,
        strength=0.0,
        theta=None,
        *,
        shape=None,
        pose=None,
        initial=None,
        tray=False,
        capture=None,
        verbose=False,
        intervals=None,
        measure=False,
        lock_z=None,
        from_hold=None,
        displacement=None,
        horizon=300,
    ):
        a = self.a
        if theta is not None:
            a.theta = theta
        rng = np.random.default_rng(seed)
        if shape is None:
            shape = int(rng.integers(6)) if strength else 0
        key = (name, shape, tray)
        if key not in self.models:
            self.models[key] = scene(name, SHAPE[name][shape], tray)
        t = self.models[key]
        m, d = t.m, t.d
        delay, window = domain(t, name, rng, strength)
        if pose is None:
            xy = CENTER + rng.uniform(-HALF, HALF)
            yaw = rng.uniform(-0.4, 0.4) + np.pi * rng.integers(2)
        else:
            xy, yaw = np.asarray(pose[:2]), pose[2]
        noise = rng.uniform(-1, 1, 4) * strength * [0.006, 0.006, 0.003, np.deg2rad(6)]
        q0, w0 = (t.home, 0.076) if initial is None else initial
        actual = xy + noise[:2]
        if displacement is not None:
            # Physical location can differ from the camera lock. Never pass
            # this offset to the actor or reset the prop during recovery.
            actual = actual + displacement
        z0 = place(t, actual, yaw + noise[3], q0, w0, name)
        d.qpos[t.pos] = q0
        d.qvel[t.vel] = 0
        pose = np.eye(4)
        pose[:3, 3] = [*xy, (Z[name] if lock_z is None else lock_z) + noise[2]]
        c, s = np.cos(yaw), np.sin(yaw)
        pose[:2, :2] = [[c, -s], [s, c]]
        if from_hold is None:
            from_hold = initial is not None
        a.resume = q0 if from_hold else None
        a.begin(Lock(name, Track(name, pose, 0.0, 2)), [*q0, w0])
        body = d.body(name)
        hist = np.zeros((window, 7))
        last = np.zeros(7)
        delayed = w0
        row = {
            "name": name,
            "seed": seed,
            "strength": strength,
            "shape": shape,
            "lift": 0.0,
            "rise": 0.0,
            "distance": 0.0,
            "cross": 0.0,
            "height": 0.0,
            "vy": 0.0,
            "vz": 0.0,
            "vx": 0.0,
            "recontact": False,
            "hit": "",
            "landed": False,
            "release": 0,
            "transfer": from_hold,
            "lock": [*xy.tolist(), float(yaw)],
            "close_ticks": 0,
        }
        peak = np.zeros(7)
        torque = peak.copy()
        accel = peak.copy()
        low = np.array(q0)
        high = low.copy()
        rel = None
        hold = None
        follow = 0
        swing = 0
        live = 0
        work = 0.0
        t_start = d.time
        vel_samples = []
        tip_samples = []
        sample_times = []
        estimates = np.zeros(7)
        start_swing = None
        for step in range(horizon):
            if hold is None:
                raw = hist.mean(0)
                state = SimpleNamespace(
                    q=d.qpos[t.pos],
                    qd=a.velocity_input(raw, last),
                    width=float(d.qpos[t.fingers[0]] - d.qpos[t.fingers[1]]),
                )
                last = raw
                if measure:
                    estimates = np.maximum(estimates, abs(state.qd))
                try:
                    cmd = a.next_target(state)
                except RuntimeError as exc:
                    row["hit"] = str(exc)
                    break
                if cmd is None:
                    hold = np.r_[state.q, state.width]
                    target = hold
                    phase = "hold"
                else:
                    phase, target, _ = cmd
                    if phase == "swing":
                        swing += 1
                        if swing == 1:
                            row["tip_z"] = float(d.site_xpos[t.tip, 2])
                            start_swing = len(tip_samples)
                            row["pick_s"] = d.time - t_start
                    elif phase == "close":
                        row["close_ticks"] += 1
            else:
                follow += 1
                if (follow >= 10 and row["landed"]) or follow > 85:
                    break
            n = (
                10
                if not strength
                else max(5, 10 + round(rng.uniform(-4, 4) * strength))
            )
            if intervals is not None:
                n = int(intervals[step % len(intervals)])
            lag = (
                min(n - 1, max(0, delay + round(rng.uniform(-1.5, 1.5) * strength)))
                if strength
                else 0
            )
            if n <= len(hist):
                hist[:-n] = hist[n:]
                recent = hist[-n:]
            else:
                recent = np.empty((n, 7))
            for j, sample in enumerate(recent):
                if j == lag:
                    d.ctrl[:7] = target[:7]
                    d.ctrl[7:] = [0.5 * delayed, -0.5 * delayed]
                    delayed = target[-1]
                mj.mj_step(m, d)
                sample[:] = d.qvel[t.vel]
                if measure:
                    work += (
                        float(abs(sample * d.qfrc_actuator[t.vel]).sum())
                        * m.opt.timestep
                    )
                np.maximum(peak, abs(sample), out=peak)
                np.maximum(torque, abs(d.qfrc_actuator[t.vel]), out=torque)
                np.maximum(accel, abs(d.qacc[t.vel]), out=accel)
                pos = d.qpos[t.pos]
                np.minimum(low, pos, out=low)
                np.maximum(high, pos, out=high)
                if (abs(sample) >= SPEED).any():
                    row["hit"] = "speed"
                elif (pos < a.limits[0]).any() or (pos > a.limits[1]).any():
                    row["hit"] = "position"
                elif (torque >= BUDGET - 1e-6).any():
                    row["hit"] = "torque"
                contacts, fault = t.contacts(name)
                if fault:
                    row["hit"] = fault
                if row["hit"]:
                    break
                held = contacts & FINGERS
                if not swing:
                    continue
                xyz = body.xipos
                if rel is None:
                    if held == FINGERS:
                        row["lift"] = max(row["lift"], float(xyz[2] - z0))
                    if not held and row["lift"] > 0.035 and not contacts:
                        rel = xyz.copy()
                        live = 0
                        row["release"] = swing
                        row["height"] = float(xyz[2])
                        row["origin"] = rel.tolist()
                        # cvel is centred at the subtree COM. Each prop is a
                        # separate free body with no child links.
                        row["vx"], row["vy"], row["vz"] = map(float, body.cvel[3:])
                elif not row["landed"]:
                    live += 1
                    if held:
                        if live < 5:
                            rel = None
                            row["release"] = 0
                            row["rise"] = 0.0
                        else:
                            row["recontact"] = True
                    elif contacts:
                        row["landed"] = True
                        row["distance"] = float(rel[1] - xyz[1])
                        row["cross"] = float(xyz[0] - rel[0])
                        row["impact"] = xyz.tolist()
                        row["landing"] = sorted(contacts)
                    else:
                        row["rise"] = max(row["rise"], float(xyz[2] - rel[2]))
            if n > len(hist):
                hist[:] = recent[-len(hist) :]
            if measure and phase != "hold":
                vel_samples.append(d.qvel[t.vel])
                tip_samples.append(d.site_xpos[t.tip].copy())
                sample_times.append(d.time - t_start)
            if row["hit"]:
                break
            if capture:
                capture(t, phase, row)
            if verbose and swing and swing % 5 == 0 and hold is None:
                print(
                    swing,
                    round(state.width * 1000, 1),
                    body.xipos.round(3),
                    d.joint(name + "_free").qvel[:3].round(2),
                    len(held),
                    d.qpos[t.pos].round(2),
                )
        clearance = np.minimum(low - a.limits[0], a.limits[1] - high)
        if measure and len(sample_times) >= 3:
            dt = np.diff(sample_times)
            acc = np.diff(vel_samples, axis=0) / dt[:, None]
            jerk = np.diff(acc, axis=0) / ((dt[1:] + dt[:-1])[:, None] * 0.5)
            tips = np.array(tip_samples)
            length = np.linalg.norm(np.diff(tips, axis=0), axis=1)
            row.update(
                work=work,
                path=float(length.sum()),
                acc_rms=float(np.sqrt(np.mean(acc**2))),
                jerk_rms=float(np.sqrt(np.mean(jerk**2))),
                motion_s=sample_times[-1],
                estimated_peak=float(max(estimates / SPEED)),
            )
            if start_swing is not None and start_swing < len(tips):
                row["backswing"] = float(
                    tips[start_swing:, 1].max() - tips[start_swing, 1]
                )
                row["low_s"] = float(
                    np.sum(dt[:start_swing][tips[:start_swing, 2] < 0.04])
                )
        row.update(
            peak=peak.tolist(),
            accel=accel.tolist(),
            torque=torque.tolist(),
            clearance=clearance.tolist(),
            ratio=float(max(peak / SPEED)),
            phase=phase if step else "start",
            steps=step + 1,
        )
        self.end = (d.qpos[t.pos].copy(), float(-np.diff(d.qpos[t.fingers]).item()))
        return row
