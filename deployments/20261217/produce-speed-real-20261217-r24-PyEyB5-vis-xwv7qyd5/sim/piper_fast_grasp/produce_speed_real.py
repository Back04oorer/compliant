"""Operator-confirmed throws using measured feedback. No physics integration."""

from dataclasses import replace
from itertools import islice
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .produce_continuous import direct, fast, flow, toss
from .produce_once import Lock, OneShot
from .produce_rhythm import swings
CENTER=np.array([-.41,-.015])
HALF=np.array([.15,.15])
from .produce_speed import OUT, SpeedEnvelope, condition
from .produce_vision import Tracker

WEIGHTS = OUT / "edges" / "selected.npz"


def supported(lock):
    from scripts.produce_wrist.bounds import inside
    xyz, yaw = lock.track.xyza()
    return (np.isfinite(lock.track.pose).all() and np.isfinite(lock.dz)
            and inside(xyz[:2], yaw, CENTER, HALF))


class Selector:
    def __init__(self):
        self.tracker = Tracker(None)
        self.previous = None

    def update(self, view, stamp, now):
        t = self.tracker
        t.accept(
            stamp,
            {n: (uid, view.poses.get(n)) for n, (uid, _) in t.request().items()},
            now - stamp,
        )
        if len(view.labels) != 1:
            self.previous = None
            return None, "Place ONE prop"
        name, label = next(iter(view.labels.items()))
        uid = f"{name}-{view.count[name]}"
        last, self.previous = self.previous, uid
        if "EDGE" in label:
            return None, "Move prop away from mat edge"
        if last != uid or name not in t.ready(now) or "FP 3D" not in label:
            return None, "Waiting for stable FP 3D"
        track = replace(t.tracks[name], uid=uid, pose=t.tracks[name].pose.copy())
        lock = Lock.camera(name, track, view.models.support[name])
        if not supported(lock):
            return None, "Check 30 x 30 cm zone and yaw (+/-23 deg)"
        return lock, f"READY {uid} | G: one throw"


from scripts.produce_directness.vision import verify_reply

class Measured(SpeedEnvelope, OneShot):
    """Reuse FK, grasp and jaw update from OneShot and the speed-trained PPO."""

    def __init__(self):
        super().__init__()
        self.base = direct.load(WEIGHTS)
        self.resume = None
        self.held_at = -np.inf
        self.last_uid = None
        self.attempt = 0
        self.fault = False

    def motion_steps(self, name):
        phase = "approach" if self.resume is None else "transfer"
        yield from self.reach_commands(name, phase)
        # Exact 23 descent and 28 closure ticks used by Relay. No simulated
        # release event or future object is available in a manually fed trial.
        yield from islice(self.pick_throw(name, self.pick_params(name)), 51)
        head = condition(self.base, self.d.qpos[self.pos], self.group)
        width_at_open = None
        for i, opened, _, _, _, q, gap in swings(self, head):
            if opened == 1:
                width_at_open = -np.diff(self.d.qpos[self.fingers]).item()
            yield "swing", q, gap
        # The actor has 100 observations. A late release can finish the learned
        # 22 ticks but run out of clock during the 12 damped extension ticks.
        # Do not issue more targets, replay the last action or infer a catch.
        horizon_hold = opened != 34
        if horizon_hold:
            width = -np.diff(self.d.qpos[self.fingers]).item()
            if not (
                i + 1 == flow.LIMIT
                and 22 <= opened < 34
                and width_at_open is not None
                and width - width_at_open >= 0.006
                and np.max(abs(self.d.qvel[self.vel])) < 0.45
            ):
                raise RuntimeError(f"未完成开爪与随挥，已执行 {opened}/34 帧")
        self.timing = {
            "flow_ticks": i + 1,
            "open_tick": i + 1 - opened,
            "horizon_hold": horizon_hold,
        }

    def read_checked(self, read):
        state = read()
        now = monotonic()
        if (
            not state.ready
            or len(state.q) != 7
            or len(state.qd) != 7
            or not np.isfinite([*state.q, *state.qd, state.width]).all()
            or not 0 <= now - state.stamp <= 0.15
            or state.joint_stamp is None
            or not 0 <= now - state.joint_stamp <= 0.05
        ):
            from scripts.produce_wrist.supply import feedback_error
            raise RuntimeError(feedback_error(state, now))
        speed = max(map(abs, state.qd))
        self.peak = max(speed, self.peak)
        if speed >= fast.MAX_SPEED:
            raise RuntimeError(f"实测关节速度达到停止阈值 {speed:.3f} rad/s")
        return state

    @staticmethod
    def velocity_input(current, previous):
        # Legion reports velocity as a backward position difference over about
        # 25 ms. Lead by 8 ms at 100 Hz. Never weaken high-speed attenuation.
        estimate = current + np.clip(0.8 * (current - previous), -0.6, 0.6)
        slower = (abs(current) > 3.6) & (abs(estimate) < abs(current))
        return np.where(slower, current, estimate)

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        """Consume a fresh observation per trigger. One ID can span several attempts."""
        from scripts.produce_hz200.runtime import HZ, PERIOD
        track = lock.track
        if stop.is_set():
            return
        if self.fault:
            raise ValueError("本次会话已中止")
        if track.stamp <= self.held_at:
            raise ValueError("不能重放保持前的抓点，请等待新观测")
        self.peak = self.attenuated = 0
        state = self.read_checked(read)
        origin = self.home if self.resume is None else self.resume
        if (
            max(map(abs, state.qd)) > 0.1
            or np.max(abs(np.asarray(state.q) - origin)) > 0.02
        ):
            raise ValueError("右臂未在起姿或上次确认的保持姿态静止")
        if (
            not supported(lock)
            or track.hits < 2
            or track.misses
            or not 0 <= monotonic() - track.stamp <= 0.20
        ):
            raise ValueError("FP 3D 目标失效或超出训练范围")
        self.fault = True
        self.attempt += 1
        count = 0
        reason = "速度约束抓抛中断"
        try:
            if stop.is_set():
                return
            seed = rpc(
                "start", phase="run", profile="mit_sysid_121443_v5", control_hz=HZ
            )
            if (
                len(seed) != 8
                or not np.isfinite(seed).all()
                or np.max(abs(np.asarray(seed[:7]) - origin)) > 0.02
                or monotonic() - track.stamp > 0.20
            ):
                raise ValueError("接管期间起姿变化或目标过期")
            self.begin(lock, seed)
            previous = None
            start = deadline = monotonic()
            while True:
                if stop.is_set():
                    reason = "手动停止"
                    return
                state = self.read_checked(read)
                raw = np.asarray(state.qd)
                velocity = (
                    self.velocity_input(raw, previous)
                )
                previous = raw
                if np.max(abs(velocity)) >= fast.MAX_SPEED:
                    raise RuntimeError("估计关节速度达到停止阈值")
                command = self.next_target(
                    SimpleNamespace(q=state.q, qd=velocity, width=state.width)
                )
                if command is None:
                    if self.timing["horizon_hold"] and np.max(abs(raw)) >= 0.45:
                        raise RuntimeError("随挥时域结束，实测关节尚未减速")
                    reason = (
                        "随挥时域结束，开爪减速后保持"
                        if self.timing["horizon_hold"]
                        else "随挥完成"
                    )
                    break
                phase, target, gap = command
                stamp = frame_time()
                if not 0 <= monotonic() - stamp <= 0.20:
                    raise RuntimeError(f"第 {count + 1} 步 {phase} 相机采集帧过期，指令未发送")
                if stop.is_set():
                    return
                reply = rpc(
                    "target",
                    action_id=count + 1,
                    phase=phase,
                    target=target,
                    jaw_request=gap,
                    q_in=list(state.q),
                    qd_in=list(state.qd),
                    policy_qd=velocity.tolist(),
                    width_in=state.width,
                    feedback_time=state.stamp,
                    image_time=stamp,
                    pose_time=track.stamp,
                    pose=track.pose.tolist(),
                    fruit=lock.name,
                    uid=track.uid,
                    attempt=self.attempt,
                    mesh_dz=lock.dz,
                    attenuated_ticks=self.attenuated,
                )
                verify_reply(reply, count + 1, target, phase)
                self.accepted(reply)
                count += 1
                if pace:
                    deadline = max(deadline + PERIOD, monotonic())
                    stop.wait(max(0.0, deadline - monotonic()))
        except (ValueError, RuntimeError) as exc:
            reason = f"抓抛中断，{exc}"
            raise
        finally:
            rpc("hold", reason=reason)
        self.resume = np.array(self.read_checked(read).q)
        self.held_at = monotonic()
        self.last_uid = track.uid
        self.fault = False
        return dict(
            uid=track.uid,
            attempt=self.attempt,
            steps=count,
            seconds=monotonic() - start,
            peak_rad_s=self.peak,
            attenuated_ticks=self.attenuated,
            **self.timing,
        )
