"""Use the same frozen grasp and carry networks for preflight and RUN."""

import numpy as np

from scripts.produce_separation import runtime as base

from .policy import DIM, EXTRA, OUT, Efficient


def attach(actor):
    base.attach(actor)
    if not isinstance(actor, Efficient):
        raise TypeError("未启用 r18 反馈")
    with np.load(OUT / "selected.npz", allow_pickle=False) as data:
        w = data["efficiency"]
    if w.shape != (4, DIM) or not np.isfinite(w).all():
        raise ValueError("r18 权重异常")
    actor.weights18 = w


def verify_feedback(rows):
    base.verify_feedback(rows)
    if not all(r["r18_enabled"] for r in rows):
        raise RuntimeError("r18 未启用")
    opened = [r for r in rows if r["r17_open_tick"] > 0]
    if opened and (
        len(opened) != 34 + EXTRA
        or any(r["phase"] != "swing" or r["jaw_request"] < 0.084 for r in opened)
    ):
        raise RuntimeError("r18 回收时序异常")
