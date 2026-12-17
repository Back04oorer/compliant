"""Installed as sim.piper_fast_grasp.legion_live only in the opt-in TopCam package."""
from collections import deque
from copy import copy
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
from .mit_student import MitStudent, load as load_student
from .residual_policy import TransitResponse
from .residual_student import QuietStart, ResidualStudent

OBSERVER = Path("outputs/pose_student/legion_observer_08/aug05c3/observer.pt")
V7_TRAIN_BASE = Path("outputs/pose_student/topcam_center_20x30_02/fit/student.pt")
TIMING_SHA256 = "140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962"
OBSERVER_SHA256 = "72dfde533da9c4b828e218a5183539f2ce3a26add5aff5f61341320aaca3a497"
WINDOW_MS = 28
SHIFT_MS = 2
MAX_GAP = .050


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
            raise ValueError("关节反馈或指令回执时标倒退")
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
            if self.valid and self.score >= self.ck["threshold"]:
                self.force.copy_(raw[:,-1])


class LegionStudent(ResidualStudent):
    """Keep the centered task and V7 response. No push schedule or privileged input."""
    def __init__(self, base):
        if digest(V7) != V7_DIGEST:
            raise ValueError("V7 PPO 校验失败")
        if digest(base) != TIMING_SHA256:
            raise ValueError("J 时序版 Student 校验失败")
        torch.set_num_threads(1)
        env = plant()
        env.delayed_gripper()
        # Retain the original V7 training-pair check. This independent recipe
        # binds the exact replacement Student used in the paired timing audit.
        super().__init__(V7_TRAIN_BASE, V7, env, fine=True, wrist_reserve=True)
        timing = load_student(base)
        for field in ("control_hz","scene_name","lift_feedback","wide","centered","fast_close"):
            if getattr(timing,field) != getattr(self.actor,field):
                raise ValueError(f"J 时序版与 V7 训练基座不匹配 {field}")
        self.actor = timing
        if not (self.sustain and self.axes == 3 and self.actor.centered and self.control_hz == 100
                and self.stiffness == 40. and self.fast_close):
            raise ValueError("实验策略或工作区不匹配")
        self.sensor = ReceiptObserver(env)
        self.live = self.yielding = False
        self.reset_metrics()

    def reset_metrics(self):
        self.origin_tip = None
        self.total_response = self.response_s = self.peak_travel_mm = 0.
        self.narrow_lift = False
        self.response_start = None

    def begin(self):
        self.sensor.clear()
        if self.progress is None:
            self.reset_metrics()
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

    def prediction_state(self):
        # Predict replaces tensors except for action.zero_(), mutates QuietStart,
        # and appends to two histories. Keep the sensor and physics model shared.
        saved = vars(self).copy()
        if self.progress is not None:
            saved["sensitivity"] = copy(self.sensitivity)
            saved["response"] = copy(self.response)
            saved["response"].action = self.response.action.clone()
            sizes = len(self.options), len(self.estimates)
        else:
            sizes = None
        return saved, sizes

    def discard_prediction(self, snapshot):
        saved, sizes = snapshot
        if sizes is not None:
            del saved["options"][sizes[0]:]
            del saved["estimates"][sizes[1]:]
        self.__dict__ = saved

    def receipt_load(self):
        # A new joint sample can arrive after a vision gap. Never reuse an old load.
        if self.sensor.stamp is None or time.monotonic()-self.sensor.stamp > MAX_GAP:
            self.sensor.valid = False
            self.sensor.force.zero_()
        return self.sensor.force.clone(), self.sensor.valid

    def record_response(self, tips, now):
        if not np.isfinite(tips).all():
            raise ValueError("指尖坐标异常")
        if self.yielding and self.origin_tip is None:
            self.origin_tip = tips[0].copy()
            self.response_start = now
        if self.origin_tip is None:
            return
        elapsed = now-self.response_start
        self.response_s = self.total_response + elapsed
        travel = float(np.linalg.norm(tips-self.origin_tip, axis=1).max())
        self.peak_travel_mm = max(self.peak_travel_mm, 1000*travel)
        if not self.yielding:
            self.total_response += elapsed
            self.origin_tip = None

    def require_fresh(self, state):
        now = time.monotonic()
        require_joint_time(getattr(state, "joint_stamp", None), now)

    def predict(self, state, pose, *, previous_opening=None):
        if not self.live:
            # Read-only preview and preflight must never advance the estimator or PPO.
            return MitStudent.predict(self, state, pose, previous_opening=previous_opening)
        self.require_fresh(state)
        result = super().predict(state, pose, previous_opening=previous_opening)
        self.yielding = bool(self.response.mix[0] > 0)
        self.narrow_lift = bool(result[0][2] > 0 and state.width < .035)
        self.record_response(result[2], time.monotonic())
        return result

    def diagnostics(self):
        return dict(source_joint_time=self.sensor.stamp, source_ack=self.sensor.ack,
                    force_n=self.sensor.force[0].tolist(), confidence=self.sensor.score,
                    response_s=self.response_s, peak_travel_mm=self.peak_travel_mm, narrow_lift=self.narrow_lift,
                    valid=self.sensor.valid, in_window=self.in_window, yielding=self.yielding)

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
    print("时序版 J · Student 140e5b68 + V7 dbc7c9fb + Legion 估力 72dfde53 · 首步和 8 帧回执自检通过。", flush=True)
    return base, ctrl, camera
