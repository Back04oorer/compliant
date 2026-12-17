"""Bind the selected r12 feedback head to an r11b measured session."""

from hashlib import sha256
from itertools import pairwise

import numpy as np

from scripts.produce_wrist.runtime import load_network

from .policy import OUT, Smooth

PIN = "c7ee47563bbd72d1c79213fb78d5b25ff556a68943837f8f7a3ad37bbf5d0a4f"


def attach(actor):
    path = OUT / "r12.npz"
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("r12 权重校验失败")
    wrist = load_network()
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(wrist.w) | {"coef"} or any(
            not np.array_equal(data[k], v) for k, v in wrist.w.items()
        ):
            raise ValueError("r12 腕姿网络不匹配")
        coef = data["coef"]
    if coef.shape != (9, 16) or not np.isfinite(coef).all():
        raise ValueError("r12 反馈参数无效")
    if not isinstance(actor, Smooth) or actor.diagnostics:
        raise ValueError("r12 反馈控制器未加载")
    actor.select = wrist
    actor.coef = coef


def verify_feedback(rows):
    """Exercise the estimator in the same in-memory preflight as the bridge."""
    from sim.piper_fast_grasp.produce_speed_real import Measured

    changed = False
    for prev, row in pairwise(rows):
        if not 0 <= row["r12_guard_peak"] < 1:
            raise RuntimeError("r12 独立速度检查异常")
        if row["phase"] == "descend":
            reference = Measured.velocity_input(
                np.asarray(row["qd_in"]), np.asarray(prev["qd_in"])
            )
            if not np.allclose(reference, row["policy_qd"], atol=1e-6):
                changed = True
    if not changed:
        raise RuntimeError("r12 离线自检未观察到下探速度修正")
