"""Attach a trained r19 head to the unchanged r18 package."""

import numpy as np

from scripts.produce_efficiency import runtime as base

from .policy import DIM, OUT, SCALE, Directness


def attach(actor):
    base.attach(actor)
    if not isinstance(actor, Directness):
        raise TypeError("r19 未启用")
    with np.load(OUT / "selected.npz", allow_pickle=False) as data:
        w = data["directness"]
    if w.shape != (len(SCALE), DIM) or not np.isfinite(w).all():
        raise ValueError("r19 权重异常")
    actor.weights19 = w


def verify_feedback(rows):
    base.verify_feedback(rows)
    if not all(
        len(r["r19_action"]) == DIM and np.isfinite(r["r19_action"]).all() for r in rows
    ):
        raise RuntimeError("r19 动作缺失")
    if not any(r["r19_action"][2] for r in rows):
        raise RuntimeError("未接入 r19 接近策略")
