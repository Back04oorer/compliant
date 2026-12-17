"""Deployment-only model validation. No device access."""

from hashlib import sha256

import numpy as np

from .policy import OUT, Network

PIN = "b906d6dad5e880be0da388d94c3e1c173a186479eb0c04c4fb2085af2b54807c"


def load_network():
    path = OUT / "margin.npz"
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("r11 腕姿策略校验失败")
    net = Network(path)
    shapes = {
        "w0": (19, 48),
        "b0": (48,),
        "w1": (48, 32),
        "b1": (32,),
        "w2": (32, 4),
        "b2": (4,),
        "margin": (26, 6),
    }
    if {k: v.shape for k, v in net.w.items()} != shapes or not all(
        np.isfinite(v).all() for v in net.w.values()
    ):
        raise ValueError("r11 腕姿权重异常")
    return net
