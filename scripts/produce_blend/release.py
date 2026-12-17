"""Fine tune the seven outgoing joint drives and the opening logit."""

from .audit import read, suite
from .bench import inputs
from .policy import OUT, RELEASE, load, project
from .train import cost, learn


def misses(group, mat):
    jobs = suite(group)
    quick = project(inputs(jobs), mat)[:, -1] > 0
    a, b = [read(f"{group}_{m}") for m in ("combined", "stroke")]
    return [
        j
        for j, v, u, z in zip(jobs, a, b, quick, strict=True)
        if (v if z else u)["recontact"]
    ]


def reward(r):
    if r["fault"]:
        return -70.0
    if not r["ok"]:
        return -7.0 - 4 * r["recontact"] - cost(r)
    return (
        14
        - 0.75 * r["turn"]
        - 0.018 * r["jerk_out"]
        - 0.006 * r["jerk"]
        - 6 * r["drop"]
        - 3 * r["fraction"]
        - 2 * r["wrist"]
        - 9 * abs(r["distance"] - 0.65)
        - 4 * abs(r["launch"] - 2.11)
        - 12 * abs(r["rise"] - 0.072)
        - cost(r)
    )


if __name__ == "__main__":
    mat = load(OUT / "r15.npz")
    learn(
        "r15b",
        50,
        14,
        85683,
        RELEASE,
        reward,
        frozen=mat,
        lr=0.032,
        replay=misses("random", mat) + misses("shake", mat),
        extra=misses("dev", mat),
    )
