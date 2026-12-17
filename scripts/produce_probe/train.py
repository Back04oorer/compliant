"""On-policy MuJoCo PPO for closed-jaw test lifts, continuing and reacquisition."""

import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_recovery import episodes as env
from scripts.produce_recovery import train
from scripts.produce_side.bench import FINGERS
from sim.piper_fast_grasp import produce_probe as u
from sim.piper_fast_grasp import produce_recovery as p
from sim.piper_fast_grasp.produce_side import BUDGET


def init():
    env.init()
    env.b.a = u.Probe.trained()
    env.b.a.trim = p.load("trim.npz")["trim"]


def episode(
    weights,
    seed,
    mode,
    strength,
    training=True,
    pose=None,
    raw=False,
    drive_training=False,
    capture=None,
):
    actor = env.b.a
    policy = p.Policy(weights, np.random.default_rng(seed + 421) if training else None)
    if drive_training:
        policy.drive_rng = np.random.default_rng(seed + 465)
    rng = np.random.default_rng(seed + 3311)
    # ADC scale, saturation, bias and short-term scatter vary by episode.
    scale = rng.uniform(0.20, 0.49)
    limit = rng.uniform(1.18, 1.85)
    bias = rng.normal(0, 0.034)
    sigma = rng.uniform(0.002, 0.036)
    samples = {}
    first_z = None
    friction = None
    probe_load = []

    def sense(t, phase, r, a):
        nonlocal first_z, friction
        # Withheld stress test only. Simulate a sudden loss of finger friction
        # during the first lift. No pose reset or synthetic sensor values.
        if mode == "slip" and phase == "probe" and not a.fresh and friction is None:
            friction = t.m.geom_friction.copy()
            ids = list(t.parts[r["name"]]) + [t.m.geom(n).id for n in FINGERS]
            t.m.geom_friction[ids, :] = 0.001
        elif phase != "probe" and friction is not None:
            t.m.geom_friction[:] = friction
            friction = None
        if not raw:
            a.effort = float(
                np.clip(a.effort * scale, -limit, limit) + bias + rng.normal(0, sigma)
            )
        obj = t.d.body(r["name"])
        if capture is not None:
            capture(t, phase, r, a)
        if first_z is None:
            first_z = obj.xipos[2]
        if phase in ("probe", "close"):
            if phase == "probe":
                probe_load.append(float(max(abs(t.d.qfrc_actuator[t.vel]) / BUDGET)))
            samples[a.ticks] = (
                len(t.contacts(r["name"])[0] & FINGERS),
                float(obj.xipos[2] - first_z),
            )

    r, _ = env.run(seed, mode, policy, strength, pose=pose, show=sense)
    tr = policy.trace
    if not isinstance(actor, u.Probe):
        # Matched r9 comparison. Count dual contact before commanded reopening.
        r.update(
            probes=[],
            carried=[],
            stages=[],
            gave_up=sum(
                row[2] == p.OPEN and samples.get(tick - 1, (0,))[0] == 2
                for row, tick in zip(tr, r["stamps"])
            ),
        )
        return tr, r
    lifts = []
    for row, stage, tick, end in zip(
        tr, actor.stages, r["stamps"], r["stamps"][1:] + [r["steps"]]
    ):
        row[4] = -0.013 * (end - tick)
        if stage == u.CLOSING and row[2] == p.LIFT:
            # Penalize starting the load transfer while fingers are still travelling.
            row[4] -= min(5.0, 2.0 * abs(float(row[0][10])))
        if stage == u.CARRY:
            count, rise = samples[tick - 1]
            carried = count == 2 and rise > 0.012
            lifts.append((count, rise, carried))
            # Privileged contacts/prop height are for scoring only.
            if carried:
                row[4] += 2.0
                if row[2] == p.OPEN:
                    row[4] -= 17.0
            elif row[2] == p.OPEN:
                row[4] += 1.3
            elif row[2] == p.SWING:
                row[4] -= 10.0
    if tr:
        reward = 0.0
        if r["hit"] or r.get("estimated_peak", 1.0) >= 1:
            reward = -18.0
        elif r["status"] == "swing":
            reward = 12.0 * r["good"] + 2.0 * r["arc"] if r["lift"] >= 0.07 else -18.0
        elif r["status"] in ("veto", "expired", "release"):
            reward = -13.0
        elif r["status"] == "no_target":
            reward = 1.0 if mode == "absent" else -3.0
        else:
            reward = -5.0
        tr[-1][4] += reward
    r.update(
        peak_probe=max(probe_load, default=0.0),
        probes=actor.probes,
        carried=lifts,
        stages=actor.stages,
        gave_up=sum(
            held and q[2] == p.OPEN for (_, _, held), q in zip(lifts, actor.probes)
        ),
    )
    return tr, r


def rollout(job):
    tr, r = episode(*job)
    return tr, r["status"], r["good"], r["gave_up"], bool(r["fresh"]), r["hit"]


def fit(pool, epochs, batch_size):
    train.setup()
    import torch
    from torch import nn

    torch.manual_seed(241216)

    def model(out):
        return nn.Sequential(nn.Linear(u.OBS, 64), nn.Tanh(), nn.Linear(64, out))

    net, value = model(6), model(1)
    with torch.no_grad():
        net[2].bias[p.PRESS] = 1.60
        net[2].bias[p.PAUSE] = -1.0
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    vopt = torch.optim.Adam(value.parameters(), lr=0.007)
    rng = np.random.default_rng(90223)
    modes = ["normal"] * 6 + ["moved"] * 3 + ["shift", "blocked", "absent", "double"]
    for k in range(1, epochs + 1):
        weights = train.weights(net)
        jobs = [
            (
                weights,
                16100000 + k * batch_size + i,
                str(rng.choice(modes)),
                float(rng.choice([0.0, 0.0, 0.2, 0.5, 0.85])),
                True,
                None,
                rng.random() < 0.1,
            )
            for i in range(batch_size)
        ]
        rows = list(pool.map(rollout, jobs))
        batch = []
        for tr, *_ in rows:
            ret = 0.0
            for x, m, a, lp, r in reversed(tr):
                ret = r + 0.98 * ret
                batch.append((x, m, a, lp, ret))
        cols = [
            torch.as_tensor(np.asarray(col), dtype=d)
            for col, d in zip(
                zip(*batch),
                [torch.float32, torch.bool, torch.long, torch.float32, torch.float32],
            )
        ]
        train.update(net, value, opt, vopt, *cols, 0.025 if k < 50 else 0.009, epochs=4)
        if k == 1 or k % 5 == 0:
            print(
                k,
                Counter(r[1] for r in rows),
                "good/open-held/retry/hit",
                *(sum(bool(r[j]) for r in rows) for j in range(2, 6)),
                flush=True,
            )
        if k % 10 == 0:
            np.savez(u.OUT / f"ppo_{k:03d}.npz", **train.weights(net))


if __name__ == "__main__":
    u.OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(
        16, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool, int(sys.argv[1]), int(sys.argv[2]))
