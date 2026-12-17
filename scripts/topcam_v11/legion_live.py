"""Installed as sim.piper_fast_grasp.legion_live only in the opt-in TopCam package."""
from collections import deque
import math
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .continuous_policy import Continuous, ENCODER, INPUTS, OUTPUTS, VERSION, encode, encoder
from .legion_data import digest
from .mit_fp_vision import plant
from .mit_student import MitStudent, load as load_student

TIMING_SHA256 = "140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962"
OBSERVER_SHA256 = "72dfde533da9c4b828e218a5183539f2ce3a26add5aff5f61341320aaca3a497"
WINDOW_MS = 28
SHIFT_MS = 2
MAX_GAP = .050
POLICY = Path("outputs/pose_student/continuous_11/actor.pt")


def require_joint_time(stamp, now):
    if type(stamp) not in (float, int) or not 0 <= now-stamp <= MAX_GAP:
        raise ValueError("抓取缺少新鲜的关节时标")


class ReceiptObserver:
    """A 1 kHz unloaded reference, driven only by accepted bridge receipts."""
    def __init__(self, env):
        if mujoco.__version__ != "4.1.0" or not math.isclose(env.model.opt.timestep, .001):
            raise ValueError("估力器需要 MuJoCo 4.1.0 和 1 ms 步长")
        if digest(ENCODER) != OBSERVER_SHA256:
            raise ValueError("Legion 估力器校验失败")
        self.net = encoder().cpu()
        self.e = env
        self.d = mujoco.MjData(env.model)
        self.clear()

    def clear(self):
        self.stamp = self.ack = self.origin = None
        self.tick = 0
        self.queue = deque()
        self.positions = deque(maxlen=WINDOW_MS+1)
        self.history = deque(maxlen=7)
        # FoundationPose sets the process-wide default tensor type to CUDA
        # during registration. Keep all state on the control network's device.
        self.force = next(self.net.parameters()).new_zeros((1, 3))
        self.score = 0.
        self.policy = Continuous(self.force)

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
        elif not (self.ack < ack and self.stamp <= stamp):
            raise ValueError("关节反馈或指令回执错序")
        t, when = stamp-self.origin, ack-self.origin
        ms = round(t*1000)
        pos, vel = self.advance(ms)
        # Even a duplicate encoder sample may have a different accepted target.
        # Keep the target and the actual time interval as inputs to the next prediction.
        switch = max(ms, round(when*1000 + (SHIFT_MS if ack > stamp else 0)))
        self.queue.append((switch, u[:7].copy()))
        row = np.r_[q, v, u[:7], t, when, q-pos, v-vel]
        if not np.isfinite(row).all():
            raise ValueError("无推参考模型异常")
        self.history.append(row)
        self.stamp, self.ack = stamp, ack
        if len(self.history) >= 5:
            x = torch.from_numpy(np.stack(self.history)[None]).float()
            self.force, score = encode(self.net, x)
            self.score = float(score.item())
            if not math.isfinite(self.score) or not torch.isfinite(self.force).all():
                raise ValueError("非有限的估力结果")
            self.policy.push(self.force, score)


class LegionStudent(MitStudent):
    """Continuously correct the J Student using the last accepted feedback."""
    def __init__(self, base):
        saved = torch.load(POLICY, map_location="cpu", weights_only=True)
        if (digest(base) != TIMING_SHA256 or saved["student"] != TIMING_SHA256
                or saved["encoder"] != OBSERVER_SHA256 or saved["version"] != VERSION):
            raise ValueError("连续策略与 J 基座或估力器不一致")
        self.weights = saved["actor"]
        if self.weights.shape != (OUTPUTS, INPUTS) or not torch.isfinite(self.weights).all():
            raise ValueError("连续策略权重无效")
        torch.set_num_threads(1)
        env = plant()
        env.delayed_gripper()
        super().__init__(load_student(base), env)
        self.sensor = ReceiptObserver(env)
        self.live = False
        self.delta = np.zeros(5)

    def begin(self):
        self.sensor.clear()
        self.live = True

    def end(self):
        self.live = False
        self.sensor.clear()

    def require_fresh(self, state):
        require_joint_time(getattr(state, "joint_stamp", None), time.monotonic())

    @torch.no_grad()
    def adjust(self, action):
        if not self.live:
            return action
        x = torch.from_numpy(self.features)[None]
        prior = torch.from_numpy(action)[None].float()
        corrected = self.sensor.policy.action(self.weights, x, prior)[0].numpy().astype(float)
        self.delta = corrected-action
        return corrected

    def diagnostics(self):
        return dict(source_joint_time=self.sensor.stamp, source_ack=self.sensor.ack,
                    force_n=self.sensor.force[0].tolist(), confidence=self.sensor.score,
                    correction=self.delta.tolist())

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
        if len(ctrl.sensor.history) != 7:
            raise ValueError("估力器离线自检失败")
    finally:
        ctrl.end()
    print("连续版 J · Student 140e5b68 + 连续 PPO + Legion 估力 72dfde53 · 首步和 8 帧回执自检通过。", flush=True)
    return base, ctrl, camera
