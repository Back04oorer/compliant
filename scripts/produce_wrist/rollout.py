"""Closed-loop training environments with sampled initial states and sensor error."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_probe import train as r10

from .policy import ANGLES, CENTER, HALF, OUT, TrainingActor


def init():
    global weights
    r10.init()
    a = TrainingActor.trained()
    a.trim = r10.env.b.a.trim
    r10.env.b.a = a
    weights = dict(np.load(r10.u.OUT / "policy.npz"))


def run(job, diagnostics=False):
    seed, pose, action, dr = job
    a = r10.env.b.a
    a.select = lambda x: action

    def capture(t, phase, r, actor):
        if phase == "close" and r["close_ticks"] == 20:
            rot = t.d.site_xmat[t.tip].reshape(3, 3)
            r["az"] = float(np.arctan2(-rot[1, 0], -rot[0, 0]))
            r["tilt"] = float(np.arccos(np.clip(-rot[2, 2], -1, 1)))
            r["err"] = (t.d.site_xpos[t.tip] - t.d.body(r["name"]).xpos).copy()

    _, r = r10.episode(weights, int(seed), "normal", dr, False, pose, capture=capture)
    hit = bool(r["hit"]) or r["estimated_peak"] >= 1
    carry = r["lift"] >= 0.07 and not hit
    ok = (
        carry
        and r["status"] == "swing"
        and r["landed"]
        and r["distance"] > 0.20
        and not r["recontact"]
    )
    delta = abs(
        (r.get("az", pose[2] + np.pi / 2) - pose[2] + np.pi / 2) % np.pi - np.pi / 2
    )
    effort = min(2, r.get("work", 0) / 20.0)
    reward = (
        2.0 * ok
        + 0.9 * carry
        + 0.6 * ok * np.exp(-(((r["distance"] - 0.65) / 0.16) ** 2))
        + 0.35 * np.cos(2 * delta)
        - 0.7 * hit
        - 0.25 * r["recontact"]
        - 0.10 * effort
        - 0.05 * min(r.get("jerk_rms", 0) / 2500, 3)
        - 0.05 * min(r.get("acc_rms", 0) / 50, 2)
        - 0.18 * r["estimated_peak"]
        - 0.18 * min(r.get("pick_s", 2.5), 3)
    )
    score = [
        reward,
        ok,
        carry,
        hit,
        r["distance"],
        delta,
        r.get("az", np.nan),
        r.get("tilt", np.nan),
        *r.get("err", [np.nan] * 3),
        r["estimated_peak"],
        r.get("pick_s", 0),
        r["recontact"],
    ]
    if diagnostics:
        return score, r["hit"] or r["status"], r["ratio"], min(r["clearance"])
    return score


def random_pose(rng, n, edge=0.3):
    xy = rng.uniform(-1, 1, (n, 2))
    sides = rng.integers(0, 2, n)
    mask = rng.random(n) < edge
    xy[np.arange(n)[mask], sides[mask]] = rng.choice([-1, 1], mask.sum()) * rng.uniform(
        0.86, 1, mask.sum()
    )
    return np.column_stack((CENTER + HALF * xy, rng.uniform(-np.pi, np.pi, n)))


def pool(n=16):
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=init)


def explore():
    rng = np.random.default_rng(4116)
    with pool() as workers:
        data = []
        for i in range(16):
            jobs = []
            for j, p in enumerate(random_pose(rng, 192)):
                a = rng.choice(ANGLES)
                p[2] = a + rng.normal(0, 0.22) + np.pi * rng.integers(2)
                p[2] = (p[2] + np.pi) % (2 * np.pi) - np.pi
                off = rng.normal(0, 0.29, 3) if rng.random() < 0.6 else np.zeros(3)
                jobs.append(
                    (
                        19800000 + i * 192 + j,
                        p,
                        np.r_[a, off],
                        rng.choice([0.0, 0.0, 0.2, 0.48]),
                    )
                )
            scores = np.array(list(workers.map(run, jobs, chunksize=2)))
            data.extend([[k, *p, *a, dr, *s] for (k, p, a, dr), s in zip(jobs, scores)])
            np.save(OUT / "explore.npy", np.array(data))
            print(i, np.round(scores[:, :4].mean(0), 3), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    explore()
