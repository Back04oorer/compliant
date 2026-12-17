"""R5 policy. The approach and release actions still run on measured state at 100 Hz."""

from pathlib import Path

import numpy as np

from .produce_banana import Banana
from .produce_direct import load


class Uplift(Banana):
    lemon_end = 61

    def __init__(self, weights=Path("outputs/toss_audit/selected.npz")):
        super().__init__()
        self.carrot = np.zeros(8)
        self.lemon = np.zeros(8)
        self.use_floor = weights is not None
        if weights is not None:
            self.base = load(weights)
            self.carrot = self.base["carrot_mm"]
            if "lemon_mm" in self.base:
                self.lemon = self.base["lemon_mm"]
            if "banana_mm" in self.base:
                self.residual = self.base["banana_mm"].copy()
        for group in [self.carrot, self.lemon, self.residual]:
            if group.shape != (8,) or not np.isfinite(group).all():
                raise ValueError("invalid pick residual")

    def pick_params(self, name):
        p = super().pick_params(name)
        if name in ("carrot", "lemon"):
            offset = self.carrot if name == "carrot" else self.lemon
            p[:3] = np.array(p[:3]) + offset[:3] * 0.001
        if name in ("banana", "carrot") and self.use_floor:
            # Thin prop fit can bias the training-frame center below the
            # mesh support. Restore at most 2 mm of lost table clearance.
            center = 0.0242 if name == "banana" else 0.0206
            p[2] += float(np.clip(center - self.locked[0][2], 0.0, 0.002))
            if name == "carrot":
                # The reversed wrist runs lower at the back of the shared mat.
                xyz, yaw = self.locked
                back = np.clip((xyz[1] - 0.015) / 0.055, 0.0, 1.0)
                p[2] += 0.002 * back * max(0.0, -np.cos(yaw))
        return p

    def motion_steps(self, name):
        # Keep the full-open action intact. No changes to jaw rate or force limits.
        offset = self.carrot if name == "carrot" else self.lemon
        scale = 1.0
        ages = {"descend": 0, "close": 0, "swing": 0}
        for phase, q, gap in super().motion_steps(name):
            if name in ("carrot", "lemon") and phase in ages:
                age = ages[phase]
                ages[phase] += 1
                if phase == "descend":
                    delta = offset[3 if age < 12 else 4]
                elif phase == "close":
                    delta = offset[4]
                elif age < (44 if name == "carrot" else self.lemon_end) and gap < 0.084:
                    if name == "lemon" and age == 0:
                        width = -np.diff(self.d.qpos[self.fingers]).item()
                        scale = float(np.clip((0.059 - width) / 0.004, 0, 1))
                    delta = scale * offset[5 if age < 12 else 6 if age < 28 else 7]
                else:
                    delta = 0.0
                gap = float(np.clip(gap + 0.001 * delta, 0.018, 0.084))
            yield phase, q, gap
