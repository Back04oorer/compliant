"""Joint PPO fine tuning with encoder-derived fingertip height and speed."""

import numpy as np

from .policy import OUT, TOUCH, load
from .train import cost, learn


def reward(r):
    if r["fault"]:
        return -80.0
    perf = (
        1.7 * min(r["entry"], 0.46)
        - 2.6 * r["notch"]
        - 5 * r["hang"]
        - 0.7 * r["approach_distance"]
        - 0.15 * r["bend"]
        - 3 * r["reach_s"]
        - cost(r)
    )
    if not r["ok"]:
        return -9.0 + 0.3 * perf - 3.0 * (r["status"] == "veto")
    return (
        18
        + perf
        - 0.016 * r["tip_jerk"]
        - 0.005 * r["jerk"]
        - 2.0 * r["total"]
        - 4 * r["idle"]
        - 3 * r["close"]
        - 2 * abs(0.65 - r["distance"])
    )


def initial():
    return np.column_stack((load(OUT / "grip.npz"), load(OUT / "reach_010.npz")))


if __name__ == "__main__":
    learn("touch", 60, 14, 85263, TOUCH, reward, frozen=initial(), lr=0.022)
