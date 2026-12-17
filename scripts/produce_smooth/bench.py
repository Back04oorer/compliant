"""Paired closed-loop MuJoCo evaluation under measured clocks and domain variation."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.produce_probe import train as r10
from scripts.produce_side.bench import BUDGET, Bench
from scripts.produce_wrist.audit_r11a import PINS, trials
from scripts.produce_wrist.bounds import inside
from scripts.produce_wrist.rollout import random_pose
from scripts.produce_wrist.runtime import load_network
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF

from .policy import OUT, REACH, Actor

BAGS = Path("outputs/produce_wrist/rollout-lCGttV/runs/produce_speed_real")


def logs():
    samples = []
    for name in PINS:
        for rows, _ in trials(BAGS, name):
            r = rows[0]
            t = np.array([z["monotonic"] for z in rows])
            intervals = np.diff(np.rint((t - t[0]) * 1000)).astype(int)
            pose = np.array(r["pose"])
            p = [*pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])]
            samples.append(
                (
                    np.array(r["q_in"]),
                    r["width_in"],
                    intervals,
                    r["phase"] == "transfer",
                    p,
                    r["fruit"],
                )
            )
    return samples


class ClockBench(Bench):
    def run(self, *args, **kwargs):
        kwargs["intervals"] = self.intervals
        return super().run(*args, **kwargs)


class Record(Actor):
    # Finish the diagnostic rollout to record physical peaks. A guard hit
    # always counts as failure, independent of the filtered observation.
    diagnostics = True

    def velocity_input(self, current, previous):
        if self.scatter:
            # Perturb the controller's observation, never the physical limit checks.
            current = current * self.noise[self.count]
            self.count += 1
            previous = self.last
            self.last = current
        return super().velocity_input(current, previous)

    def next_target(self, state):
        cmd = super().next_target(state)
        if cmd is not None:
            self.history.append((cmd[0], cmd[1][:7]))
            if cmd[0] in REACH:
                self.velocity_errors.append(state.qd - self.true_velocity)
        return cmd


def init(legacy_retry=False):
    global weights, starts, actor
    r10.init()
    # Match r11b on *reacquired* targets too. The local default is still r10.
    if not legacy_retry:
        r10.u.supported = lambda xy, yaw, center=CENTER: inside(xy, yaw, center, HALF)
    starts = logs()
    actor = Record.trained()
    actor.trim = r10.env.b.a.trim
    actor.select = load_network()
    r10.env.b = ClockBench()
    r10.env.b.a = actor
    weights = dict(np.load(r10.u.OUT / "policy.npz"))


def pool(n=16, legacy_retry=False):
    return ProcessPoolExecutor(
        n,
        mp_context=mp.get_context("spawn"),
        initializer=init,
        initargs=(legacy_retry,),
    )


def cases(rng, n, offset=30000000, edge=0.30):
    poses = random_pose(rng, n, edge)
    data = []
    for i, pose in enumerate(poses):
        if np.linalg.norm(pose[:2]) > 0.55:
            pose[0] = -np.sqrt(0.55**2 - pose[1] ** 2)
        start = int(rng.integers(0, 13))
        dr = float(rng.choice([0.0, 0.15, 0.32, 0.45]))
        scatter = float(rng.choice([0.0, 0.0, 0.045, 0.075]))
        data.append(
            (offset + i, pose, start, dr, bool(rng.integers(0, 2)), scatter, "normal")
        )
    return data


def run(job):
    case, action = job
    seed, pose, start, dr, clock, scatter, mode = case
    q, w, dt, transfer, _, _ = starts[start]
    r10.env.starts = [(q, w, dt, transfer)]
    r10.env.b.intervals = dt if clock else None
    actor.action = action
    actor.scatter = scatter
    if scatter:
        rng = np.random.default_rng(seed + 1037)
        actor.noise = np.clip(rng.normal(1, scatter, (1101, 7)), 0.70, 1.30)
        actor.last = np.zeros(7)
        actor.count = 0
    # The capture hook runs after the last 1 ms physics step of each command.
    # Copy the velocity for the next observation, outside the control inputs.
    actor.true_velocity = np.zeros(7)
    actor.velocity_errors = []

    def observe(t, phase, row, a):
        a.true_velocity = t.d.qvel[t.vel].copy()

    _, r = r10.episode(weights, seed, mode, dr, False, pose, capture=observe)
    tags = np.array([p for p, _ in actor.history])
    ctrl = np.array([x for _, x in actor.history])
    reach = np.isin(tags, REACH)
    step = np.degrees(np.diff(ctrl, axis=0))
    i = np.flatnonzero((tags[1:] == "descend") & (tags[:-1] != "descend"))
    if len(i):
        at = step[i]
        transition = np.max(abs(at))
        wrist = np.max(abs(at[:, 6]))
    else:
        transition = wrist = 0.0
    changes = step[reach[1:] & reach[:-1]]
    accel = np.diff(step, axis=0)[reach[2:] & reach[1:-1] & reach[:-2]]
    rms = np.sqrt((changes**2).mean()) if changes.size else 0.0
    rough = np.sqrt((accel**2).mean()) if accel.size else 0.0
    guard = max(actor.raw_peak, actor.guard_peak, r.get("estimated_peak", 0.0))
    fault = r["hit"] or ("estimate" if guard >= 1.0 else "")
    valid = (
        not fault
        and r["status"] == "swing"
        and r["lift"] >= 0.07
        and r["landed"]
        and r["distance"] > 0.2
        and not r["recontact"]
    )
    return {
        "seed": seed,
        "name": r["name"],
        "ok": int(valid),
        "fault": fault,
        "status": r["status"],
        "steps": len(tags),
        "transfer": int(transfer),
        "transition": transition,
        "wrist": wrist,
        "rms": rms,
        "rough": rough,
        "peak_step": np.max(abs(changes)) if changes.size else 0.0,
        "jerk": r.get("jerk_rms", 0.0),
        "acc": r.get("acc_rms", 0.0),
        "speed": r["ratio"],
        "estimate": r.get("estimated_peak", 0.0),
        "guard": guard,
        "torque": float(np.max(r["torque"] / BUDGET)),
        "margin": min(r["clearance"]),
        "work": r.get("work", 0.0),
        "peak": r["peak"],
        "forces": r["torque"],
        "raw": actor.raw_peak,
        "velocity_rmse": float(np.sqrt(np.mean(np.square(actor.velocity_errors)))),
        "accel": r["accel"],
        "arc": int(r["arc"] and valid),
        "total": r.get("motion_s", 0.0),
        "pick": r.get("pick_s", 0.0),
        "vy": -r["vy"],
        "launch": float(np.linalg.norm([r["vx"], r["vy"], r["vz"]])),
        "distance": r["distance"],
        "rise": r["rise"],
        "recontact": int(r["recontact"]),
        "lift": r["lift"],
        "retry": len(r["fresh"]),
    }


def batch(ex, jobs, actions):
    return list(ex.map(run, zip(jobs, actions), chunksize=2))


def stats(rows):
    ok = [r for r in rows if r["ok"]]
    usable = [r for r in rows if r["transition"] > 0]
    out = {"n": len(rows), "ok": len(ok), "fault": sum(bool(r["fault"]) for r in rows)}
    for k in [
        "transition",
        "wrist",
        "rms",
        "rough",
        "peak_step",
        "jerk",
        "acc",
        "total",
        "pick",
        "vy",
        "launch",
        "distance",
        "work",
        "velocity_rmse",
    ]:
        data = (
            usable if k in ("transition", "wrist", "rms", "rough", "peak_step") else ok
        )
        if k == "velocity_rmse":
            data = rows
        out[k] = round(float(np.mean([r[k] for r in data])), 4) if data else None
    for k in ["speed", "guard", "torque", "estimate", "margin"]:
        out[k] = round(float((min if k == "margin" else max)(r[k] for r in rows)), 4)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = cases(np.random.default_rng(415), 144, offset=29000001)
    with pool() as ex:
        for a in [
            None,
            np.zeros(12),
            np.array([-1, -1, 0, 0, -0.7, -0.7, -0.8, -0.8, -0.5, -0.5, 0.4, 0.4]),
        ]:
            rows = batch(ex, jobs, [a] * len(jobs))
            print(stats(rows), flush=True)
            print(
                [(r["seed"], r["fault"]) for r in rows if r["fault"]][:10], flush=True
            )
