"""Offline measured-loop emulation; neither camera nor motor API."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np

from sim.piper_fast_grasp.produce_banana import Banana
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_toss import FINGERS, contained
from sim.piper_fast_grasp.produce_vision import Track

from .recording import lock, model, place, record

SHAPES = [
    (0.9, 0.85, 0.5),
    (0.92, 0.92, 0.55),
    (0.85, 0.80, 0.5),
    (0.95, 0.96, 0.6),
    (1, 1, 1),
    (0.9, 0.88, 0.52),
]


class Experiment:
    def __init__(self, fade=True, *, rows=None, actor=None, shapes=SHAPES):
        self.a = Banana(None) if actor is None else actor
        self.shapes = shapes
        self.a.fade = fade
        self.models = {}
        self.rows = record() if rows is None else rows
        self.name = self.rows[0]["fruit"]
        self.xy, self.yaw = lock(self.rows)
        self.initial = self.rows[0]["q_in"]
        self.width = self.rows[0]["width_in"]
        stamps = np.array([r["monotonic"] for r in self.rows])
        self.dt = np.diff(np.rint((stamps - stamps[0]) * 1000).astype(int))

    def trial(
        self, offset, seed=0, shape=0, video=None, short=False, jitter=False, drag=0.0
    ):
        a = self.a
        name = self.name
        if shape not in self.models:
            self.models[shape] = model(
                shape=self.shapes[shape],
                name=name,
                floor=0.0045 if shape != 4 else 0.002,
            )
        t = self.models[shape]
        m, d = t.m, t.d
        rng = np.random.default_rng(seed)
        xy, yaw = self.xy, self.yaw
        bias = np.zeros(2)
        angle = 0.0
        z = self.rows[0]["pose"][2][3] + self.rows[0]["mesh_dz"]
        response = 0.076
        if seed:
            if seed % 3:
                xy = np.array([-0.37, -0.015]) + rng.uniform(-1, 1, 2) * [0.092, 0.139]
                yaw = rng.uniform(-0.38, 0.38) + np.pi * rng.integers(2)
            bias = rng.uniform(-0.003, 0.003, 2)
            angle = rng.uniform(-0.04, 0.04)
            z += rng.uniform(-0.0018, 0.0018)
            response *= rng.uniform(0.84, 1.2)
        m.actuator_biasprm[7:, 2] = -m.actuator_gainprm[7:, 0] * response
        if not hasattr(t, "original_damping"):
            t.original_damping = m.dof_damping[t.vel].copy()
        m.dof_damping[t.vel] = t.original_damping
        z0 = place(t, xy + bias, yaw + angle, self.initial, self.width, name)
        t.width = t.delayed = self.width
        m.dof_damping[t.vel] += drag * a.kd
        d.qpos[t.pos] = self.initial
        d.qvel[t.vel] = 0
        pose = np.eye(4)
        pose[:3, 3] = [*xy, z]
        c, s = np.cos(yaw), np.sin(yaw)
        pose[:2, :2] = [[c, -s], [s, c]]
        if name == "carrot":
            a.carrot = np.asarray(offset)
        elif name == "lemon":
            a.lemon = np.asarray(offset)
        elif name == "banana":
            a.residual = np.asarray(offset)
        a.resume = self.initial if self.rows[0]["phase"] == "transfer" else None
        a.begin(
            Lock(name, Track(self.rows[0]["uid"], pose, 0.0, 2)),
            [*self.initial, self.width],
        )
        a.attenuated = 0
        peak = 0.0
        dual = 0
        high = 0.0
        release = None
        rise = 0.0
        land = False
        recontact = False
        hit = ""

        past = np.zeros((25, 7))
        prev = np.zeros(7)
        body = d.body(name)
        opened = False
        complete = False
        follow = 0
        grip_lift = 0.0

        initial_gap = None
        vz = wrist = pitch = 0.0
        trace = []
        impact_error = None
        low_speed = 0.0
        for i in range(390):
            if not complete:
                raw = past.mean(0)
                est = a.velocity_input(raw, prev)
                prev = raw
                if np.max(abs(est)) >= 5:
                    hit = "speed"
                    break
                state = SimpleNamespace(
                    q=d.qpos[t.pos],
                    qd=est,
                    width=float(d.qpos[t.fingers[0]] - d.qpos[t.fingers[1]]),
                )
                try:
                    cmd = a.next_target(state)
                except RuntimeError as e:
                    hit = str(e)
                    break
                if cmd is None:
                    complete = True
                    hold = [*state.q, state.width]
                    phase, target = "hold", hold
                else:
                    phase, target, gap = cmd
                    if phase == "swing":
                        if initial_gap is None:
                            initial_gap = state.width
                        opened |= gap == 0.084
                        if not opened and high < 0.045 and short and i > 135:
                            break
            else:
                follow += 1
                if follow > 130:
                    break
            d.ctrl[:7] = target[:7]
            d.ctrl[7:] = [0.5 * t.delayed, -0.5 * t.delayed]
            t.delayed = target[-1]
            n = self.dt[i % len(self.dt)] if jitter and not complete else 10
            n = max(1, min(len(past), n))
            past[:-n] = past[n:]
            for sample in past[-n:]:
                mj.mj_step(m, d)
                sample[:] = d.qvel[t.vel]
                # Look for finger/table and arm contacts between control ticks
                # as well as at the end of each interval in the full evaluation.
                if not short and any(
                    (a_id in t.robot or b_id in t.robot)
                    and a_id not in t.parts[name]
                    and b_id not in t.parts[name]
                    for a_id, b_id in d.contact.geom
                ):
                    hit = "collision"
            peak = max(peak, float(np.max(abs(past[-n:]))))
            if peak >= 5:
                hit = "speed"
                break
            names, err = t.contacts(name)
            if err or hit:
                hit = err or hit
                break
            z = float(body.xipos[2])
            held = names & FINGERS
            if held == FINGERS and not opened:
                dual += 1
                grip_lift = max(grip_lift, z - z0)
            high = max(high, z - z0)
            if phase == "swing" and release is None:
                trace.append([d.time, d.qpos[t.pos[5]], d.site_xpos[t.tip, 2]])
            if (opened or grip_lift > 0.05) and not held and release is None:
                release = z
                vz = float(d.joint(name + "_free").qvel[2])
                if len(trace) > 14:
                    ts, w, z_tip = np.array(trace).T
                    wrist = float(
                        np.degrees(abs(w[-1] - np.interp(ts[-1] - 0.13, ts, w)))
                    )
                    pitch = float(
                        np.degrees(np.arccos(np.clip(-d.site_xmat[t.tip, 8], -1, 1)))
                    )
                    times = np.arange(ts[0], ts[-1], 0.01)
                    curve = np.interp(times, ts, z_tip)
                    speed = (curve[4:] - curve[:-4]) * 25.0
                    if len(speed) > 6:
                        low_speed = float(
                            np.maximum(0, np.maximum.accumulate(speed) - speed)[
                                6:
                            ].mean()
                        )
            if release is not None and not land:
                if held:
                    recontact = True
                if names - held:
                    land = True
                    impact_error = float(
                        np.linalg.norm(body.xipos[:2] - [-0.20, -0.46])
                    )
                else:
                    rise = max(rise, z - release)
            if video:
                video(t, i, phase, z - z0, held)
            if short and i > 115 and grip_lift < 0.025:
                break
        tray = bool(
            not hit and complete and "tray_base" in names and contained(*t.bounds(name))
        )
        return {
            "lift": round(grip_lift, 4),
            "high": round(high, 4),
            "both": dual,
            "peak": round(peak, 4),
            "tray": tray,
            "rise": round(rise, 4),
            "hit": hit,
            "again": recontact,
            "gap": round((initial_gap or 0) * 1000, 1),
            "ticks": i - follow,
            "vz": round(vz, 3),
            "wrist": round(wrist, 2),
            "pitch": round(pitch, 2),
            "dip": round(low_speed, 4),
            "dist": impact_error,
        }
