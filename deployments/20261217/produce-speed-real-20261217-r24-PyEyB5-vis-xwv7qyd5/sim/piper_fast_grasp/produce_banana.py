"""PPO banana residuals. Keep the existing actuator interface and other fruits."""

from pathlib import Path

import numpy as np

from .produce_speed_real import Measured


class Banana(Measured):
    def __init__(self, weights=Path("outputs/banana_retry/selected.npz")):
        super().__init__()
        self.fade = True
        self.residual = np.zeros(8)
        if weights is not None:
            with np.load(weights, allow_pickle=False) as f:
                self.residual = f["residual_mm"].copy()
        if self.residual.shape != (8,) or not np.isfinite(self.residual).all():
            raise ValueError("invalid banana residuals")

    def pick_params(self, name):
        p = super().pick_params(name)
        if name == "banana":
            p[:3] = np.array(p[:3]) + self.residual[:3] * 0.001
        return p

    def motion_steps(self, name):
        ages = {"descend": 0, "close": 0, "swing": 0}
        for phase, q, gap in super().motion_steps(name):
            if name == "banana" and phase in ages:
                age = ages[phase]
                ages[phase] += 1
                if phase == "descend":
                    delta = self.residual[3] if age < 12 else self.residual[4]
                elif phase == "close":
                    delta = self.residual[4]
                else:
                    # Thick objects already oppose closure. Fade out the extra
                    # squeeze by measured aperture to avoid delaying release.
                    if age == 0:
                        width = -np.diff(self.d.qpos[self.fingers]).item()
                        gain = (
                            float(np.clip((0.040 - width) / 0.004, 0.0, 1.0))
                            if self.fade
                            else 1.0
                        )
                    delta = (
                        gain * self.residual[5 if age < 22 else 6 if age < 45 else 7]
                        if gap < 0.084
                        else 0.0
                    )
                gap = float(np.clip(gap + 0.001 * delta, 0.018, 0.084))
            yield phase, q, gap
