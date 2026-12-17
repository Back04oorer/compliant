"""PPO on vector velocity changes, lateral reversals and launch outcomes."""

from .policy import STROKE
from .train import cost, learn


def reward(r):
    if r["fault"]:
        return -60.0
    if not r["ok"]:
        return -7.0 - 1.5 * r["recontact"] - cost(r)
    return (
        22
        - 1.4 * r["turn"]
        - 13 * r["lateral"]
        - 8 * r["reverse"]
        - 7 * r["back"]
        - 5 * r["drop"]
        - 4 * r["brake"]
        - 2 * r["fraction"]
        - 0.01 * r["tip_jerk"]
        - 3 * r["wrist"]
        - 6 * abs(r["distance"] - 0.65)
        - 7 * max(0, 2.03 - r["launch"])
        - 12 * abs(0.072 - r["rise"])
        - 2 * r["total"]
        + min(0.36, r["valley"])
        - cost(r)
    )


if __name__ == "__main__":
    learn("stroke", 60, 14, 85344, STROKE, reward, lr=0.025)
