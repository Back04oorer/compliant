"""r20 measured-state adapter. No simulator state, transport or device startup."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_directness import runtime as base
from scripts.produce_rate.control import DualRate
from sim.piper_fast_grasp.produce_side import Side
from sim.piper_fast_grasp.produce_side_limits import check_position, check_speed
from sim.piper_fast_grasp.student_trial import jaw_waypoint

from .estimator import features
from .policy import AXES, SHAPE, observed

MODEL = Path("outputs/produce_hz200/selected.npz")
PIN = "a45fc70aa967551c01b80610f32c2bd28902954a6959d491712af947bf1cab48"
HZ = 200
PERIOD = 1.0 / HZ


def attach(actor):
    base.attach(actor)
    if (
        not isinstance(actor, LiveMotor)
        or sha256(MODEL.read_bytes()).hexdigest() != PIN
    ):
        raise ValueError("r20 控制器或权重不匹配")
    with np.load(MODEL, allow_pickle=False) as ck:
        if (
            int(ck["hz"]) != HZ
            or int(ck["reference_hz"]) != HZ // 2
            or str(ck["base_sha256"])
            != sha256((base.OUT / "selected.npz").read_bytes()).hexdigest()
            or not np.array_equal(ck["axis_group"], AXES)
            or ck["w"].shape != SHAPE
            or ck["predictor"].shape != (7, 4)
            or not np.isfinite(ck["predictor"]).all()
            or not np.isfinite(ck["w"]).all()
        ):
            raise ValueError("r20 反馈模型不匹配")
        actor.net = ck["w"][AXES]
        actor.predictor = ck["predictor"]
        actor.predict_gain = float(ck["gain"])


class LiveMotor(DualRate):
    settings = (0.5, 0.0)

    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.prev2 = self.last_cmd.copy()
        self.seed_cmd = self.last_cmd.copy()
        self.shift = np.zeros(8)
        self.last_ack = None
        self.ack_age = 12.0

    def accepted(self, reply):
        # Both timestamps are on the same machine's monotonic clock.
        stamp = reply.get("ack")
        if (
            not isinstance(stamp, (float, int))
            or not np.isfinite(stamp)
            or stamp < self.sample_stamp
            or (self.last_ack is not None and stamp <= self.last_ack)
        ):
            raise RuntimeError("r20 回执时间无效")
        self.last_ack = stamp
        self.ack_age = 1000 * (stamp - self.sample_stamp)

    def velocity_input(self, current, previous):
        self.raw20 = current
        result = super().velocity_input(current, previous)
        check_speed(result, "r20 速度估计")
        return result

    def next_target(self, state):
        # Exactly the historical 10 and 20 ms action taps of the r20 estimator.
        i = len(self.applied)
        prev = self.applied[-2] if i >= 2 else self.seed_cmd
        older = self.applied[-4] if i >= 4 else self.seed_cmd
        age = 12.0 if i == 0 else 1000 * (self.last_ack - self.sample_stamp + PERIOD)
        q = np.asarray(state.q)
        z = features(q, self.raw20, prev[:7], older[:7], age)
        state.q = q + self.predict_gain * np.einsum("ij,ij->i", z, self.predictor)
        check_position(state.q, "r20 预测", self.limits)
        old, mid = self.last_cmd, self.secondary
        cmd = super().next_target(state)
        self.coast24.apply(self, state, cmd, mid)
        if cmd is None:
            return None
        phase, _, gap = cmd
        ref = self.last_cmd
        x = observed(
            phase,
            mid,
            state.q,
            state.qd,
            state.width,
            ref,
            old,
            self.prev2,
            gap,
            self.ack_age,
        )
        mu = np.einsum("ij,ij->i", x, self.net)
        self.shift = 0.58 * self.shift + 0.42 * np.tanh(mu)
        out = ref.copy()
        d = self.d
        if mid:
            self.d = self.inner_data
        try:
            out[:7] = Side.pd_target(self, phase, ref[:7] + 0.035 * self.shift[:7], gap)
        finally:
            self.d = d
        out[7] = jaw_waypoint(
            ref[7] + 0.00065 * self.shift[7],
            old[7],
            state.width,
            PERIOD,
            fast_close=True,
        )
        check_position(out[:7], "r20 指令", self.limits)
        if not 0 <= out[7] <= 0.1 or abs(out[7] - old[7]) > 0.16 * PERIOD + 1e-8:
            raise RuntimeError("r20 夹爪步长无效")
        self.prev2 = old
        self.applied[-1] = self.last_cmd = out
        self.log20 = {
            "r20_mid": mid,
            "r20_reference_tick": self.ticks,
            "r20_shift": self.shift.tolist(),
            "r20_q": state.q.tolist(),
            "r20_age_ms": age,
            "r20_previous_age_ms": self.ack_age,
        }
        # DualRate's simulated actuator queue is never sent to the follower.
        return phase, out.tolist(), gap


def verify_feedback(rows):
    if len(rows) % 2 or not rows:
        raise RuntimeError("r20 指令对缺失")
    base.verify_feedback(rows[::2])
    for i, row in enumerate(rows):
        ref = rows[i - i % 2]
        if (
            row["action_id"] != i + 1
            or row["r20_mid"] != bool(i % 2)
            or row["r20_reference_tick"] != i // 2 + 1
            or row["phase"] != ref["phase"]
            or row["jaw_request"] != ref["jaw_request"]
            or row["r17_open_tick"] != ref["r17_open_tick"]
            or (i % 2 and row["r17_decisions"])
            or not 0 <= row["r12_guard_peak"] < 1
            or len(row["r20_shift"]) != 8
            or not np.isfinite(row["r20_shift"]).all()
        ):
            raise RuntimeError(f"r20 第 {i + 1} 步双频时序异常")
        check_speed(row["policy_qd"], "r20 离线估计")
        check_speed(row["qd_in"], "r20 离线实测")
        check_position(row["target"][:7], "r20 离线指令")
    if not np.any(np.abs(np.array([r["r20_shift"] for r in rows])[1::2]) > 1e-6):
        raise RuntimeError("r20 中间步未启用")
