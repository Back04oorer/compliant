"""Offline 100 Hz pick and toss. One continuous scene, no return waypoint."""

import mujoco
import numpy as np

from .produce_continuous import PickSwing, arc, direct, fast, flow, ppo, toss
from .produce_layout import CENTER as MAT_CENTER
from .student_trial import jaw_waypoint

CENTER = MAT_CENTER + [0.040, 0.0]
HALF = np.array([0.100, 0.150])  # XY of the tracked grasp origin, metres
AIM = np.array([-0.20, -0.46])
BASELINE = flow.INCLINE / "selected.npz"


def sample(name, rng):
    xy = CENTER + rng.uniform(-HALF, HALF)
    yaw = rng.uniform(-0.40, 0.40) + rng.integers(2) * np.pi
    return np.array([*xy, yaw])


def swings(table, head, rng=None):
    opened = 0
    if "response" in head:
        origin = table.d.qpos[table.pos].copy()
        integral = np.zeros(7)
        response = 0.0
    for i in range(flow.LIMIT):
        x = flow.state(table, i, opened)
        mean = flow.predict(head, x)
        if "context" in head:
            mean = mean + head["context"][table.group, i]
        if "response" in head:
            # Estimate tracking lag from the accumulated PD setpoints and
            # observed joint displacement in this lift. Zero on a new pick.
            if i == 32:
                motion = table.d.qpos[table.pos] - origin
                error = (integral - motion) @ motion / max(motion @ motion, 1e-6)
                response = np.clip(error - 0.22, 0.0, 0.22)
            if i >= 32:
                v = table.d.qvel[table.vel]
                gain = head["response"][table.group, i]
                mean[:7] += response * gain * (v * table.kd / direct.UNITS)
                if "tracking_context" in head:
                    mean += (response / 0.22) * head["tracking_context"][table.group, i]
        if "velocity" in head:
            # A learned residual on the high-speed part of joint feedback.
            # Applied before decoding. Neither the measured speed nor PD gains change.
            v = table.d.qvel[table.vel]
            feature = np.sign(v) * np.maximum(abs(v) - 3.85, 0.0)
            mean[:7] = (
                np.clip(mean[:7], -1.5, 1.5) + head["velocity"][table.group] * feature
            )
        a = (
            mean
            if rng is None
            else mean + rng.standard_normal(8).astype(np.float32) * flow.SIGMA
        )
        q, gap = direct.decode(table, a)
        if opened or gap == 0.084:
            opened += 1
        if opened > 22:
            # The original actor only saw the first 22 open ticks. Continue the
            # learned residual under actuator damping while extending the horizon.
            pos = table.d.qpos[table.pos]
            q = pos + 0.12 * (q - pos)
        if "response" in head and i < 32:
            x_q = table.d.qpos[table.pos].copy()
        yield i, opened, x, a, mean, q, gap
        if "response" in head and i < 32:
            integral += (table.d.ctrl[:7] - x_q) * table.kp / table.kd * toss.DT
        if opened >= 34:
            break


class Rhythm(PickSwing):
    def __init__(self):
        super().__init__()
        self.learning = False
        self.samples = []
        self.placements = {}
        self.new_scene()

    def new_scene(self):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.ctrl[:] = np.r_[self.home, 0.038, -0.038]
        d.qpos[self.pos] = self.home
        d.qpos[self.fingers] = [0.038, -0.038]
        self.width = self.delayed = 0.076
        self.first = True
        self.hold = self.home.copy()
        for name in ppo.NAMES:
            self.remove(name)
        mujoco.mj_forward(self.m, d)

    def remove(self, name):
        j = self.d.joint(name + "_free")
        j.qpos[:3] = [3.0 + ppo.NAMES.index(name), 2.0, -2.0]
        j.qvel[:] = 0.0
        self.placements.pop(name, None)

    def visual_pose(self, name):
        return self.lock

    def step(self, phase, q, gap):
        d = self.d
        q = self.pd_target(phase, q, gap)
        measured = -np.diff(d.qpos[self.fingers]).item()
        gap = jaw_waypoint(gap, self.width, measured, 0.01, fast_close=True)
        self.tick(q, gap)
        pos = d.qpos[self.pos]
        if (pos < self.limits[0]).any() or (pos > self.limits[1]).any():
            raise RuntimeError("joint_limit")
        contacts, fault = self.contacts(self.target)
        if fault:
            raise RuntimeError(fault)
        return contacts

    def pick(self, name, placement, wait=12, bias=None):
        self.target = name
        self.peak = 0.0
        self.monitor = None
        self.placements[name] = placement
        toss.Table.place(self, name)
        for _ in range(wait):
            self.step("wait", self.hold, 0.084)
        body = self.d.body(name)
        delta = np.zeros(4) if bias is None else bias
        self.lock = (
            body.xpos.copy() + delta[:3],
            np.arctan2(body.xmat[3], body.xmat[0]) + delta[3],
        )
        previous = self.first
        self.first = True
        self.above(name)
        self.first = False
        for cmd in self.reach_commands(name, "approach" if previous else "transfer"):
            self.step(*cmd)
        self.monitor = arc.FlightCheck()
        # Flow.pick_throw encodes the same grasp origin and close prompt as Legion.
        for i, cmd in enumerate(self.pick_throw(name, self.pick_params(name))):
            contacts = self.step(*cmd)
            if i == 50:
                break
        return contacts

    def swing(self, head, rng=None):
        """The only commands after closing are those sampled from the actor."""
        self.head = head
        d, name = self.d, self.target
        body = d.body(name)
        self.batch = []
        self.monitor = arc.FlightCheck()
        self.monitor.active = True
        self.monitor.recontact = False
        row = {
            "name": name,
            "status": "miss",
            "rise": 0.0,
            "pitch": 0.0,
            "peak": 0.0,
            "vz": 0.0,
            "release": 0,
            "impact": None,
            "dist": 1.0,
            "lift": 0.0,
            "dip": 0.0,
            "end_speed": 0.0,
        }
        prev = d.site_xpos[self.tip].copy()
        prev_vel = np.zeros(3)
        velocities = []
        released = landed = False
        last_grip = opened = 0
        launch_z = None
        penalty = 0.0
        try:
            for i, opened, x, a, mean, q, gap in swings(self, head, rng):
                self.batch.append([x, a, mean, 0.0])
                contacts = self.step("swing", q, gap)
                tip = d.site_xpos[self.tip]
                v = (tip - prev) * 100.0
                prev = tip.copy()
                cost = direct.costs(
                    self.speeds, self.monitor.accel, self.monitor.torque, True
                )
                penalty += float(0.25 * cost.sum())
                reward = -0.25 * cost.sum() - 0.025 * min(
                    4.0, np.sum((v - prev_vel) ** 2) / 0.018
                )
                if not released:
                    velocities.append(v)
                    reward -= 0.15 * flow.incline_cost(v) + 0.012
                    if i > 6:
                        reward -= 0.10 * max(0.0, 0.42 - np.linalg.norm(v))
                    if contacts == toss.FINGERS:
                        last_grip = i + 1
                        row["lift"] = max(
                            row["lift"], float(body.xipos[2] - self.lock[0][2])
                        )
                    if not contacts and last_grip and row["lift"] > 0.08:
                        released = True
                        launch_z = body.xipos[2]
                        tilt = d.site_xmat[self.tip].reshape(3, 3)[:, 2]
                        row.update(
                            release=i + 1,
                            vz=float(d.joint(name + "_free").qvel[2]),
                            pitch=float(
                                np.degrees(np.arccos(np.clip(-tilt[2], -1.0, 1.0)))
                            ),
                            forward=float(-tilt[1]),
                            xyz=body.xipos.tolist(),
                        )
                    if opened and (not last_grip or row["lift"] < 0.08):
                        raise RuntimeError("grasp")
                prev_vel = v
                self.batch[-1][-1] = float(reward)
                if released:
                    if contacts:
                        raise RuntimeError("recontact")
                    row["rise"] = max(row["rise"], float(body.xipos[2] - launch_z))
            if not released or not opened:
                raise RuntimeError("no_release")
            self.hold = d.qpos[self.pos].copy()
            row["end_speed"] = float(abs(d.qvel[self.vel]).max())
            self.monitor.active = False
            for k in range(115 if rng is None else 51):
                contacts = self.step("wait", self.hold, 0.084)
                if contacts & toss.FINGERS:
                    raise RuntimeError("recontact")
                if not landed:
                    if not contacts:
                        row["rise"] = max(row["rise"], float(body.xipos[2] - launch_z))
                    else:
                        landed = True
                        row.update(
                            impact=body.xipos.tolist(),
                            dist=float(np.linalg.norm(body.xipos[:2] - AIM)),
                        )
                if any(not c.startswith("tray_") for c in contacts):
                    raise RuntimeError("outside")
                if rng is not None and landed and k > 25:
                    break
            if self.monitor.recontact:
                raise RuntimeError("recontact")
            if landed and (
                rng is not None
                or ("tray_base" in contacts and toss.contained(*self.bounds(name)))
            ):
                row["status"] = "ok"
        except fast.SpeedLimit:
            row["status"] = "speed"
        except RuntimeError as exc:
            row["status"] = str(exc)
        if len(velocities) > 12:
            speed = np.linalg.norm(velocities, axis=1)[6:]
            row["dip"] = float((np.maximum.accumulate(speed) - speed).max())
            row["accel_rms"] = float(
                np.sqrt(np.mean(np.diff(velocities, axis=0) ** 2)) * 100
            )
        row["peak"] = self.peak
        row["cost"] = penalty
        self.remove(name)
        return row
