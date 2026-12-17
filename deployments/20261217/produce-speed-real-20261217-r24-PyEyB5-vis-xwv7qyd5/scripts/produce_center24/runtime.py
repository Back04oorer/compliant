"""Bind the frozen descent and centering heads to the existing r21 session."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_coast22 import policy as coast
from scripts.produce_dive23 import phase
from scripts.produce_dive23 import policy as dive
from scripts.produce_reach21 import runtime as reach

R22 = "38e9bce43ff54e04fe3faae3e9cd3cf909da1374b43f224f0b5d782546a18c5c"
R23 = "10db8b7cabc26203da99ec9be5784360b4f1e80568f1fcd59881d69c017e92bb"
R24 = "7094610194bbe160de26687983d7744473e6d1964e992840c087baff4d393d59"


def weights(model, digest, shape, parent):
    path = Path("outputs") / (model + ".npz")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{model} 权重校验不通过")
    with np.load(path, allow_pickle=False) as cp:
        w = cp["w"]
        if (
            str(cp["parent"]) != parent
            or int(cp["hz"]) != 200
            or w.shape != shape
            or not np.isfinite(w).all()
        ):
            raise ValueError(f"{model} 参数不匹配")
        if digest == R24 and not (
            cp["delayed"]
            and str(cp["dive_sha"]) == R23
            and str(cp["coast_sha"]) == R22
            and np.allclose(cp["basis"], coast.BASIS, rtol=1e-13, atol=1e-15)
            and np.allclose(cp["filter_mask"], coast.MASK, rtol=1e-13, atol=1e-15)
            and np.allclose(
                cp["apply_mask"], coast.MASK * coast.SEPARATE, rtol=1e-13, atol=1e-15
            )
        ):
            raise ValueError("r24 随挥参数不匹配")
        return w


def attach(actor):
    reach.attach(actor)
    w = weights("produce_dive23/r23", R23, dive.SHAPE, R22)
    actor.weights24 = weights("produce_center24/r24", R24, coast.SHAPE, reach.PIN)
    # Use the same generators as the evaluation without monkey-patching classes.
    actor.motion_steps = dive.wrap(w).__get__(actor)
    actor.pick_throw = phase.start(w).__get__(actor)


class Center:
    def begin(self, selection, seed):
        self.coast24 = coast.Coast(self.weights24, delayed=True)
        super().begin(selection, seed)
