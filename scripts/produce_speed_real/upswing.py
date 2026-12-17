"""Offline-only PPO on the closure bank. Train a residual on the existing action head."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.piper_fast_grasp import produce_speed_train as tr
from sim.piper_fast_grasp.produce_banana import Banana
from sim.piper_fast_grasp.produce_speed import condition
from sim.piper_fast_grasp.produce_speed_real import WEIGHTS, Measured

from .paired import update

OUT = Path("outputs/toss_audit/feedback")
# Smooth basis on the learned motor output. No path or release schedule.
B = np.exp(-0.5 * ((np.arange(100)[:, None] - np.arange(14, 82, 8)) / 5.0) ** 2)
B /= np.maximum(B.sum(axis=1, keepdims=True), 1.0)
SCALE = np.array([0.03, 0.072, 0.025, 0.063, 0.037, 0.23, 0.056, 0.28])
GAIN = np.clip((np.arange(100) - 31) / 8, 0, 1) * np.clip(
    (88 - np.arange(100)) / 10, 0, 1
)


def expand(theta):
    ctx = (B @ theta[..., :8] * SCALE).astype(np.float32)
    gain = np.clip(1.16 + B @ theta[..., 8:] * 0.62, 0, 1.48)
    return ctx, (gain * GAIN[:, None]).astype(np.float32)


class Trial(tr.Training):
    def swing(self, head, rng=None):
        self.trace = []
        self.raw = self.d.qvel[self.vel].copy()
        self.history = np.tile(self.raw, (25, 1))
        self.factor = np.clip(
            (0.040 + np.diff(self.d.qpos[self.fingers]).item()) / 0.004, 0, 1
        )
        r = super().swing(head, rng)
        self.result = r
        return r

    def step(self, phase, q, gap):
        if phase == "swing":
            k = len(self.trace)
            if self.group == 0 and gap < 0.084:
                delta = self.factor * residual[5 if k < 22 else 6 if k < 45 else 7]
                gap = np.clip(gap + delta * 0.001, 0.018, 0.084)
            if self.group in (1, 2) and k < 44 and gap < 0.084 and self.apply_carrot:
                gap = np.clip(
                    gap + carrot[5 if k < 12 else 6 if k < 28 else 7] * 0.001,
                    0.018,
                    0.084,
                )
            self.trace.append(
                [
                    self.d.site_xpos[self.tip, 2],
                    self.d.qpos[self.pos[5]],
                    gap,
                    self.d.qpos[self.pos[6]],
                ]
            )
        return super().step(phase, q, gap)

    def advance(self):
        if not self.lag:
            return super().advance()
        # Restore true physical velocity before stepping. Estimate only actor inputs.
        self.d.qvel[self.vel] = self.history[-1]
        super().advance()
        self.history[:-10] = self.history[10:]
        self.history[-10:] = self.speeds
        raw = self.history.mean(0)
        self.d.qvel[self.vel] = Measured.velocity_input(raw, self.raw)
        self.raw = raw


def init():
    global table, base, data, damping, residual, carrot
    table = Trial()
    base = tr.direct.load(WEIGHTS)
    carrot = np.load(OUT.parent / "carrot/raw.npz")["residual_mm"]
    residual = Banana().residual
    data = np.load(tr.OUT / "states.npy")
    damping = table.m.dof_damping[table.vel].copy()


def run(job):
    index, domain, theta = job
    t = table
    row = data[index]
    g = int(row[1])
    t.lag = domain != 0
    t.m.dof_damping[t.vel] = damping + domain * t.kd * 0.10
    head = condition(base, row[6 + t.pos], g)
    t.apply_carrot = theta is not None
    if theta is None:
        delta = np.zeros((100, 8), np.float32)
    else:
        delta, gain = expand(theta)
        head["response"] = np.broadcast_to(gain, (4, *gain.shape))
    t.trial(row, delta, head)
    r = t.result
    trace = np.array(t.trace)
    k = r["release"]
    opened = np.flatnonzero(trace[:, 2] >= 0.084)
    open_at = int(opened[0]) if len(opened) else 100
    wrist = dip = vz = j7 = 0.0
    if k > 16:
        z = trace[:k, 0]
        v = (z[4:] - z[:-4]) * 25
        dip = float(np.maximum(0.0, np.maximum.accumulate(v) - v)[6:].mean())
        vz = float(v[-1])
        wrist = float(abs(trace[k - 1, 1] - trace[k - 14, 1]))
        j7 = float(abs(trace[k - 1, 3] - trace[k - 14, 3]))
    ok = r["status"] == "ok" and open_at <= 66
    score = (
        17 * ok
        + 18 * min(r["rise"] / 0.15, 1)
        + 4 * (r["rise"] >= 0.103)
        + 5 * min(r["vz"] / 1.75, 1)
        + 4 * min(vz / 1.68, 1)
        + 8 * min(wrist / 0.14, 1)
        + 4 * min(j7 / 0.37, 1)
        + 6 * min(r["forward"] if k else 0.0, 0.45)
        - 56 * dip
        - 47 * min(0.3, r["dist"])
        - 0.22 * r["cost"]
        - 0.20 * r.get("accel_rms", 0)
        - 12 * max(0.0, r["peak"] - 4.05) ** 2
        - 2 * r["end_speed"]
        - 8 * (r["status"] == "recontact")
        - 0.45 * max(0, open_at - 65)
    )
    if r["status"] in ("speed", "joint_limit", "collision"):
        score = -60.0
    return [
        score,
        float(ok),
        r["rise"],
        r["vz"],
        vz,
        np.degrees(wrist),
        dip,
        r["peak"],
        r["dist"],
        open_at,
        r.get("accel_rms", 0),
        r["pitch"],
        np.degrees(j7),
        float(r["status"] == "recontact"),
    ]


def save(step, theta):
    ctx = base["context"].copy()
    delta, gain = expand(theta)
    ctx += delta
    np.savez(
        OUT / f"swing_{step:03d}.npz",
        **{**base, "context": ctx},
        upswing_theta=theta,
        response=gain,
        carrot_mm=carrot,
    )


def train(pool, steps=160):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(81017)
    ids = [np.flatnonzero((data[:, 1] == g) & (data[:, 0] < 970260)) for g in range(4)]
    theta = torch.nn.Parameter(torch.zeros((4, B.shape[1], 15), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.010)
    for step in range(steps + 1):
        old = theta.detach().numpy().copy()
        if step % 40 == 0:
            save(step, old)
        if step == steps:
            break
        sigma = 0.17 - 0.09 * step / steps
        noise = rng.normal(0, sigma, (7, *old.shape))
        jobs = []
        for j in range(len(noise)):
            for g in range(4):
                i = rng.choice(ids[g])
                domain = rng.choice([0, 0, 0.2, 0.8, 1.3, 1.8, 2.0, 2.3])
                jobs.extend((i, domain, old[g] + s * noise[j, g]) for s in (1, -1))
        rewards = np.array(list(pool.map(run, jobs)))[:, 0].reshape(-1, 4, 2)
        update(theta, opt, noise, sigma, rewards, 8, floor=0.8, pooled=True)
        if step % 5 == 0:
            print(step, rewards.mean((0, 2)), np.max(abs(old)), flush=True)


def evaluate(pool, steps, split):
    ids = np.flatnonzero(data[:, 0] >= 970260)
    ids = ids[(data[ids, 0] >= 970270) == (split == "test")]
    for step in steps:
        theta = (
            np.load(OUT / f"swing_{step:03d}.npz")["upswing_theta"]
            if step >= 0
            else [None] * 4
        )
        jobs = [(i, d, theta[int(data[i, 1])]) for i in ids for d in (0, 1, 2)]
        rows = np.array(list(pool.map(run, jobs)))
        np.save(OUT / f"{split}_{step:03d}.npy", rows)
        for g in range(4):
            r = rows[np.repeat(data[ids, 1] == g, 3)]
            print(
                step,
                g,
                len(r),
                r.mean(0).round(3),
                "10cm",
                sum((r[:, 1] > 0) & (r[:, 2] >= 0.1)),
                "max",
                r[:, 7].max(),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    init()
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        if len(sys.argv) == 1:
            train(pool)
        else:
            evaluate(pool, list(map(int, sys.argv[2:])), sys.argv[1])
