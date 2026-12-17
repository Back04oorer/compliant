"""r21 inference for the measured 200 Hz actor. No motion or device entry point."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.produce_hz200 import runtime as motor
from scripts.produce_wrist.policy import ANGLES

from .envelope import EXTRA

OUT = Path("outputs/produce_reach21")
PIN = "6585be19c78721882d90925fa503b5cde1c03ddcdb20e97381690f2988c723b1"


class Wrist21:
    def __init__(self, base):
        self.base = base
        model = OUT / "selected.npz"
        spec = json.loads((OUT / "candidate.json").read_text())
        if (
            sha256(model.read_bytes()).hexdigest() != PIN
            or spec["policy_head_sha256"] != PIN
            or spec["parent_sha256"] != motor.PIN
            or spec["clear_center"] is not False
            or tuple(spec["union_extension_m"]) != EXTRA
            or spec["original_radius_m"] != 0.55
            or spec["original_box_m"] != [-0.56, -0.26, -0.165, 0.135]
        ):
            raise ValueError("r21 中段扩区或父模型不匹配")
        with np.load(model, allow_pickle=False) as ck:
            self.w = ck["w"]
            if (
                str(ck["parent"]) != motor.PIN
                or int(ck["epoch"]) != spec["epoch"]
                or int(ck["hz"]) != motor.HZ
                or int(ck["reference_hz"]) != 100
                or self.w.shape != (14, 5)
                or not np.isfinite(self.w).all()
            ):
                raise ValueError("r21 策略参数不匹配")

    def __call__(self, obs):
        # Match variant.Adapt on each observation, including a fresh retry.
        out = self.base(obs).copy()
        x, y, c, s, cc, ss, b, k, l = obs
        a = out[0]
        lat = y * 0.75
        state = np.array(
            [
                1,
                x,
                lat,
                c * 0.4,
                s * 0.4,
                cc * 0.6,
                ss * 0.6,
                b,
                k,
                l,
                np.sin(a),
                np.cos(a),
                l * np.sin(a),
                x * x,
            ],
            np.float32,
        ) * min(1.2, lat**4)
        out[[0, 7, 8, 6, 5]] += np.tanh(state @ self.w) * [0.42, 0.70, 0.90, 0.50, 0.32]
        out[0] = np.clip(out[0], ANGLES[0], ANGLES[-1])
        return out


def attach(actor):
    motor.attach(actor)
    actor.select = Wrist21(actor.select)
