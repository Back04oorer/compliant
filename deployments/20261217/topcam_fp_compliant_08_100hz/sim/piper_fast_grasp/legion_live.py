"""Installed as sim.piper_fast_grasp.legion_live only in the opt-in TopCam package."""
from collections import deque
import math
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .legion_audit import checkpoint, inference
from .legion_data import digest
from .legion_observer import V7, V7_DIGEST
from .mit_fp_vision import plant
from .mit_student import MitStudent
from .residual_policy import TransitResponse
from .residual_student import QuietStart, ResidualStudent

OBSERVER = Path("outputs/pose_student/legion_observer_08/aug05c3/observer.pt")
OBSERVER_SHA256 = "72dfde533da9c4b828e218a5183539f2ce3a26add5aff5f61341320aaca3a497"
WINDOW_MS = 28
SHIFT_MS = 2
MAX_GAP = .050
MAX_RESPONSE_S = .75
MAX_TRAVEL_M = .065


class GripCheck:
    """Wait at the first low lift request for the 40 mm cube, without extra squeeze."""
    def __init__(self):
        self.hold = None
        self.confirmed = False
        self.evidence = 0
        self.started = None

    def apply(self, result, state, height, yielding, now):
        action, goal, tips = result
        if self.confirmed:
            return result
        if self.hold is None:
            if yielding or height > .034 or action[2] <= 0 or goal[7] > .041:
                return result
            self.hold = np.array(state.q, dtype=float)
            self.tip = tips[0].copy()
            self.started = now
        if yielding or np.linalg.norm(tips[0]-self.tip) > .010:
            raise ValueError("夹持确认期间末端偏移或让位，本轮停止")
        if not np.isfinite([state.effort, state.width]).all() or state.width < .035:
            raise ValueError("夹持反馈异常或空夹，停止抬升")
        if now-self.started >= .30:
            raise ValueError("300 ms 内没有确认夹持，停止抬升")
        if goal[7] > .041:
            raise ValueError("夹持确认期间策略放弃闭爪，本轮停止")
        loaded = state.width <= .041 and state.effort <= -.8
        self.evidence = self.evidence+1 if loaded else 0
        if self.evidence >= 2:
            self.confirmed = True
            self.hold = None
            return result
        # Keep the original opening request. StudentTrial still applies the
        # jaw slew/lead limits, and both normal bridge checks remain in force.
        return action, np.r_[self.hold, goal[7]], np.stack([tips[0], self.tip])


def require_joint_time(stamp, now):
    if type(stamp) not in (float, int) or not 0 <= now-stamp <= MAX_GAP:
        raise ValueError("柔顺抓取缺少新鲜的关节时标")


class ReceiptObserver:
    """A 1 kHz unloaded reference, driven only by accepted bridge receipts."""
    def __init__(self, env):
        if mujoco.__version__ != "4.1.0" or not math.isclose(env.model.opt.timestep, .001):
            raise ValueError("估力器需要 MuJoCo 4.1.0 和 1 ms 步长")
        if digest(OBSERVER) != OBSERVER_SHA256:
            raise ValueError("Legion 估力器校验失败")
        self.net, self.ck = checkpoint(OBSERVER)
        self.net.cpu()
        if ([self.ck[k] for k in ("history", "confirm", "reference", "threshold")] != [5, 3, True, .65]
                or not all(torch.isfinite(p).all() for p in self.net.parameters())):
            raise ValueError("Legion 估力器配置不匹配")
        self.e = env
        self.d = mujoco.MjData(env.model)
        self.clear()

    def clear(self):
        self.stamp = self.ack = self.origin = None
        self.tick = 0
        self.queue = deque()
        self.positions = deque(maxlen=WINDOW_MS+1)
        # One extra row supplies the difference for the earliest confirmation.
        self.history = deque(maxlen=self.ck["history"]+self.ck["confirm"])
        # FoundationPose sets the process-wide default tensor type to CUDA
        # during registration. Keep all state on the control network's device.
        self.force = next(self.net.parameters()).new_zeros((1, 3))
        self.score, self.valid = 0., False
        self.invalid_since = None

    def advance(self, ms):
        e, d = self.e, self.d
        while self.tick < ms:
            while self.queue and self.queue[0][0] <= self.tick:
                d.ctrl[e.arm] = self.queue.popleft()[1]
            mujoco.mj_step(e.model, d)
            self.positions.append(d.qpos[e.qa].copy())
            self.tick += 1
        pos = self.positions[-1]
        vel = ((pos-self.positions[0])*1000 + max(0, WINDOW_MS-ms)*self.v0)/WINDOW_MS
        return pos, vel

    @torch.no_grad()
    def consume(self, packet, action_id, target, now):
        """Same q, qd, joint_stamp and monotonic as the MCAP target_accepted row."""
        if not isinstance(packet, dict) or packet.get("action_id") != action_id:
            raise ValueError("缺失或错序的柔顺指令回执")
        try:
            stamp, ack = float(packet["joint_stamp"]), float(packet["ack"])
            q, v, u = (np.asarray(packet[k], float) for k in ("q", "qd", "target"))
            width = float(packet["width"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("柔顺反馈格式异常") from exc
        require_joint_time(stamp, now)
        if (not stamp <= ack <= now or not 0 <= width <= .1 or q.shape != (7,) or v.shape != (7,)
                or u.shape != (8,) or not np.isfinite(np.r_[q,v,u]).all() or not np.array_equal(u, target)):
            raise ValueError("柔顺反馈或目标与本次指令不符")
        if self.origin is None:
            self.origin = stamp
            self.v0 = v.copy()
            e, d = self.e, self.d
            mujoco.mj_resetData(e.model, d)
            d.joint("box_free").qpos[:3] = [2., 2., 1.]
            d.qpos[e.qa] = d.ctrl[e.arm] = q
            d.qvel[e.dofs] = v
            d.qpos[e.fingers] = d.ctrl[e.jaws] = [.5*width, -.5*width]
            self.positions.append(q.copy())
        elif not (0 < ack-self.ack <= MAX_GAP and 0 <= stamp-self.stamp <= MAX_GAP):
            raise ValueError("关节反馈或指令回执中断")
        t, when = stamp-self.origin, ack-self.origin
        ms = round(t*1000)
        pos, vel = self.advance(ms)
        # Even a duplicate encoder sample may have a different accepted target.
        # Retain that command for physics but invalidate the affected network windows.
        switch = max(ms, round(when*1000 + (SHIFT_MS if ack > stamp else 0)))
        self.queue.append((switch, u[:7].copy()))
        row = np.r_[q, v, u[:7], t, when, q-pos, v-vel]
        if not np.isfinite(row).all():
            raise ValueError("无推参考模型异常")
        self.history.append(row)
        self.stamp, self.ack = stamp, ack
        self.force.zero_()
        if len(self.history) >= self.ck["history"]:
            x = torch.from_numpy(np.stack(self.history)[None]).float()
            raw, score, valid = inference(self.net, self.ck, x)
            self.score, self.valid = float(score[0,-1]), bool(valid[0,-1])
            if not math.isfinite(self.score) or not torch.isfinite(raw[0,-1]).all():
                raise ValueError("非有限的估力结果")
            if self.valid:
                self.invalid_since = None
                if self.score >= self.ck["threshold"]:
                    self.force.copy_(raw[:,-1])
            elif self.invalid_since is None:
                self.invalid_since = ack
            elif ack-self.invalid_since > .080:
                raise ValueError("连续缺少有效估力窗口")


class LegionStudent(ResidualStudent):
    """Keep the centered task and V7 response. No push schedule or privileged input."""
    def __init__(self, base):
        if digest(V7) != V7_DIGEST:
            raise ValueError("V7 PPO 校验失败")
        torch.set_num_threads(1)
        env = plant()
        env.delayed_gripper()
        super().__init__(base, V7, env, fine=True, wrist_reserve=True)
        if not (self.sustain and self.axes == 3 and self.actor.centered and self.control_hz == 100
                and self.stiffness == 40. and self.fast_close):
            raise ValueError("实验策略或工作区不匹配")
        self.sensor = ReceiptObserver(env)
        self.live = self.yielding = False
        self.reset_guard()

    def reset_guard(self):
        self.grip = GripCheck()
        self.origin_tip = None
        self.total_response = 0.
        self.response_start = None

    def begin(self):
        self.sensor.clear()
        if self.progress is None:
            self.reset_guard()
        else:
            # A manual pause during a response is terminal. Otherwise discard the
            # old evidence but retain accepted task progress and the V7 time window.
            self.sensitivity = QuietStart()
            k = self.sensor.force.new_tensor([self.stiffness])
            self.response = TransitResponse(k, touch=True, responsive=True, wide=True)
        self.live, self.yielding = True, False

    def end(self):
        self.live = self.yielding = False
        self.sensor.clear()
        if self.grip.hold is not None:
            self.grip = GripCheck()

    def receipt_load(self):
        return self.sensor.force.clone(), self.sensor.valid

    def limit_response(self, tips, now):
        if not np.isfinite(tips).all():
            raise ValueError("指尖坐标异常")
        if self.yielding and self.origin_tip is None:
            self.origin_tip = tips[0].copy()
            self.response_start = now
        if self.origin_tip is None:
            return
        elapsed = now-self.response_start
        if (self.total_response+elapsed >= MAX_RESPONSE_S
                or np.linalg.norm(tips-self.origin_tip, axis=1).max() >= MAX_TRAVEL_M):
            raise ValueError("柔顺响应超出实验时长或位移限制，本轮停止")
        if not self.yielding:
            self.total_response += elapsed
            self.origin_tip = None

    def require_fresh(self, state):
        now = time.monotonic()
        require_joint_time(getattr(state, "joint_stamp", None), now)
        if self.sensor.stamp is not None:
            require_joint_time(self.sensor.stamp, now)

    def predict(self, state, pose, *, previous_opening=None):
        if not self.live:
            # Read-only preview and preflight must never advance the estimator or PPO.
            return MitStudent.predict(self, state, pose, previous_opening=previous_opening)
        self.require_fresh(state)
        if self.yielding and not self.sensor.valid:
            raise ValueError("让位期间失去有效估力")
        result = super().predict(state, pose, previous_opening=previous_opening)
        self.yielding = bool(self.response.mix[0] > 0)
        now = time.monotonic()
        self.limit_response(result[2], now)
        return self.grip.apply(result, state, result[2][0,2]-self.env.surface, self.yielding, now)

    def diagnostics(self):
        return dict(source_joint_time=self.sensor.stamp, source_ack=self.sensor.ack,
                    force_n=self.sensor.force[0].tolist(), confidence=self.sensor.score,
                    valid=self.sensor.valid, in_window=self.in_window, yielding=self.yielding,
                    grip_wait=self.grip.hold is not None, grip_confirmed=self.grip.confirmed,
                    grip_samples=self.grip.evidence)

    def accept_receipt(self, packet, action_id, target):
        if not self.live:
            raise ValueError("未进入柔顺抓取")
        self.sensor.consume(packet, action_id, target, time.monotonic())
        super().accept()


def load(base, prior, camera):
    """Exercise both policy and observer before homing, with no bridge or camera."""
    ctrl = LegionStudent(base)
    state = SimpleNamespace(q=ctrl.env.start_joints, qd=np.zeros(7), width=.076)
    pose = np.r_[camera.area.center, 1., 0., 0., 0.]
    nominal = prior.predict(state, pose)
    ctrl.begin()
    try:
        state.joint_stamp = state.stamp = time.monotonic()
        first = ctrl.predict(state, pose)
        for a,b in zip(first, nominal, strict=True):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)
        ctrl.check(state, pose, first[1], first[2], camera.area, None)
        for i in range(8):
            t = i*.01
            target = np.r_[state.q, state.width]
            packet = dict(q=state.q, qd=state.qd, width=state.width, target=target,
                          joint_stamp=t, ack=t+.006, action_id=i+1)
            ctrl.sensor.consume(packet, i+1, target, t+.007)
        if not ctrl.sensor.valid:
            raise ValueError("估力器离线自检失败")
    finally:
        ctrl.end()
    print("实验真机 P · V7 PPO dbc7c9fb + Legion 估力 72dfde53 · 首步和 8 帧回执自检通过。", flush=True)
    print("40 mm 方块 · 低位闭爪等待夹持反馈，最长 300 ms，未确认不抬升。", flush=True)
    return base, ctrl, camera
