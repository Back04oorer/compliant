"""Train the blend between the two 100 Hz joint-action experts."""

from .policy import REACH
from .train import cost, learn


def reward(r):
    if r["fault"]:
        return -60.0
    perf = (
        3.0 * min(r["entry"], 0.53)
        - 3.8 * r["notch"]
        - 4 * r["hang"]
        - 1.2 * r["approach_distance"]
        - 0.24 * r["bend"]
        - 3 * r["reach_s"]
        - cost(r)
    )
    if not r["ok"]:
        return -6.0 + 0.5 * perf - 3.0 * (r["status"] == "veto")
    return (
        14
        + perf
        - 0.026 * r["tip_jerk"]
        - 0.006 * r["jerk"]
        - 1.8 * r["total"]
        - 2 * abs(0.65 - r["distance"])
    )


if __name__ == "__main__":
    learn("reach", 60, 14, 85263, REACH, reward, lr=0.026)
