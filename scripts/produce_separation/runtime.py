"""Bind the tested r17d feedback heads to the r12 measured session."""

from hashlib import sha256

import numpy as np

from scripts.produce_blend.policy import Blend
from scripts.produce_flow.policy import Continuous
from scripts.produce_retry.policy import Recovery
from scripts.produce_smooth import runtime as smooth
from scripts.produce_sweep.policy import Sweep
from sim.piper_fast_grasp.produce_probe import CARRY, CLEAR
from sim.piper_fast_grasp.produce_recovery import LABELS

from .policy import OUT, Separate, load

PIN = "bb43f85716d98e58aa38c3cab67f97cb8f09d8328aed666cc71a10c3ecde959f"


class Release(Separate, Recovery, Blend, Sweep, Continuous):
    """Same method order as the synthetic RGB-D camera actor."""

    def decisions_this_tick(self):
        # OPEN and CLEAR can share a motor tick. Do not drop the earlier event.
        events = []
        for i in range(len(self.tick_decisions) - 1, -1, -1):
            if self.tick_decisions[i] != self.ticks:
                break
            events.append([self.stages[i], LABELS[self.policy.trace[i][2]]])
        return events[::-1]


def attach(actor):
    if not isinstance(actor, Release):
        raise TypeError("r17d 控制器未接入")
    smooth.attach(actor)
    path = OUT / "r17d.npz"
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("r17d 权重校验失败")
    # Recursively validate each frozen layer against its original checkpoint.
    actor.weights17 = load(path)
    with np.load(path, allow_pickle=False) as w:
        actor.flow_weights = w["flow"]
        actor.sweep_weights = w["sweep"]
        actor.blend_weights = w["blend"]
        actor.recovery_weights = w["recover"]


def verify_lifts(rows):
    start = None
    carry = None
    count = 0
    for row in rows:
        phase = row["phase"]
        events = row["r17_decisions"]
        choices = [choice for stage, choice in events if stage == CARRY]
        if phase == "probe":
            if start is None:
                start = row["tip_z"]
            if row["jaw_request"] != 0.018 or choices:
                raise RuntimeError("r17d 试提中提前张爪或提前决策")
        elif start is not None:
            if not row["tip_z"] > start + 0.01 or len(choices) != 1:
                raise RuntimeError("r17d 试提高度或决策缺失")
            carry = choices[0]
            if phase == "reopen" and events != [[CARRY, "open"], [CLEAR, "lift"]]:
                raise RuntimeError("r17d 重抓决策顺序异常")
            start = None
            count += 1
        elif choices:
            raise RuntimeError("r17d 缺少闭爪试提")
        if phase in ("reopen", "observe") and carry != "open":
            raise RuntimeError("r17d 重抓前未决定张爪")
        if phase == "swing" and carry != "swing":
            raise RuntimeError("r17d 挥臂前缺少携带决策")
    if start is not None or not count:
        raise RuntimeError("r17d 未完成试提")


def verify_feedback(rows):
    smooth.verify_feedback(rows)
    verify_lifts(rows)
    # Keep the original preflight and additionally prove the new motor
    # output was active on the actual traced full-open requests.
    active = 0
    for row in rows:
        if row["phase"] == "swing" and row["jaw_request"] >= 0.084:
            active += 1
        if row["r17_open_tick"] != active:
            raise RuntimeError("r17d 张爪时序不匹配")
    if any(row["phase"] == "swing" for row in rows) and active < 1:
        raise RuntimeError("r17d 未发出全开指令")
    if active and not any(row["r17_release_active"] for row in rows):
        raise RuntimeError("r17d 未启用随挥动作")
