"""Paired Gaussian PPO over the feedback parameters used after OPEN."""

import argparse
import json

import numpy as np

from . import bench
from .metrics import line
from .policy import ADAPT, DIM, OUT, VIEW_DIM, base, check_base, load, save


def reward(row):
    if row["fault"] or row["gave_up"]:
        return -90.0
    if row["mode"] == "absent":
        return -90.0 if row["retry"] or row["status"] == "swing" else 0.0
    retries = row["recoveries"]
    if not retries:
        return 0.0
    score = (
        12 * row["ok"]
        + 5 * any(e["held"] for e in retries)
        - 3 * max(0, len(retries) - 1)
    )
    score -= 18 * max(0, row["guard"] - 0.86) + 18 * max(0, row["torque"] - 0.86)
    score -= 30 * max(0, row["speed"] - 0.77) + 60 * max(0, 0.018 - row["margin"])
    for event in retries:
        m = event["motion"]
        if m is None:
            return -12.0
        score += (
            6
            - 1.6 * m["seconds"]
            - 2 * m["still"]
            - 17 * m["up"]
            - 4 * m["path"]
            - 0.55 * m["turn"]
        )
    return score


def train(
    steps=50,
    workers=16,
    seed=16435,
    adapt=False,
    view=False,
    reentry=False,
    release=False,
):
    if release:
        reentry = True
        seed += 37
    if reentry:
        view = True
        seed += 35
    if view:
        adapt = True
        seed += 24
    import torch
    from torch.distributions import Normal

    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    starts = bench.legacy.logs() + bench.b.prev.old.latest()[0]
    sweep = base.check_base()
    blend = check_base()
    dev = bench.suite("dev")
    stage = "r16c" if view else ("r16b" if adapt else "r16")
    if adapt:
        mined = bench.suite("mine")
        ids = json.loads((OUT / "training_retries.json").read_text())
        dev.extend(mined[j] for j in ids[:52])
        library = [mined[j] for j in ids[52:]]
        dev.extend(bench.cases(4986, {"shift": 27, "blocked": 18}, 96210000))
        previous = load(OUT / "r16.npz")
    xd, prior, zd = bench.actions(dev)
    width = VIEW_DIM if view else (ADAPT if adapt else DIM)
    if reentry:
        from .policy import RETURN_DIM

        stage = "r16d"
        width = RETURN_DIM
        previous = load(OUT / "r16c.npz")
    score = reward
    if release:
        from scripts.produce_blend.release import reward as swing_reward

        stage = "r16e"
        width = base.RELEASE
        previous = load(OUT / "r16d.npz")
        score = swing_reward
    w = torch.nn.Parameter(torch.zeros(len(base.SCALE), width))
    opt = torch.optim.Adam([w], lr=0.017 if view else 0.031)
    log = []
    best = -np.inf
    with bench.pool(workers) as ex:
        for i in range(steps + 1):
            if i % 10 == 0 or i == steps:
                mat = w.detach().numpy() * base.SCALE[:, None]
                if adapt:
                    mat = np.column_stack([previous, mat])
                rows = bench.batch(ex, dev, prior, zd, xd @ mat)
                s = bench.summary(rows)
                print(stage, i, line(s), flush=True)
                value = (
                    float(np.mean([score(r) for r in rows]))
                    - 100 * (len(s["hard"]) + s["lost_retry"])
                    - (0.04 if adapt else 100) * s["gave_up"]
                )
                if adapt:
                    value += (
                        0.18 * s["retry_ok"]
                        + 0.055 * s["first_retry_held"]
                        - 0.03 * s["retry_attempts"]
                    )
                log.append(dict(step=i, value=value, **s))
                print(
                    i,
                    round(value, 4),
                    *[
                        s[k]
                        for k in (
                            "retry_cases",
                            "retry_held",
                            "retry_ok",
                            "recovery_seconds",
                            "recovery_peak",
                            "recovery_still",
                            "guard",
                            "torque",
                            "faults",
                        )
                    ],
                    flush=True,
                )
                (
                    OUT
                    / {
                        "r16": "train.json",
                        "r16b": "train_b.json",
                        "r16c": "train_c.json",
                        "r16d": "train_d.json",
                        "r16e": "train_e.json",
                    }[stage]
                ).write_text(
                    json.dumps(
                        log, indent=2, allow_nan=False, default=lambda o: o.tolist()
                    )
                )
                save(OUT / f"{stage}_{i:03}.npz", mat)
                if value > best:
                    best = value
                    save(OUT / f"{stage}.npz", mat)
            if i == steps:
                break
            jobs = [
                bench.scenario(rng, 91200000 + 24 * i + j, mode)
                for j, mode in enumerate(
                    ["moved"] * 14 + ["double"] * 7 + ["shift"] * 3
                )
            ]
            if adapt:
                jobs = [library[j] for j in rng.choice(len(library), 16, replace=False)]
                jobs += [
                    bench.scenario(rng, 96510000 + 12 * i + j, m)
                    for j, m in enumerate(
                        ["shift"] * 4 + ["blocked"] * 2 + ["moved"] * 2
                    )
                ]
            x = bench.b.prev.old.inputs(jobs, starts)
            obs = torch.from_numpy(x * base.SCALE)
            state = obs.repeat(2, 1)
            sigma = 0.36 - 0.23 * i / steps
            if view:
                sigma *= 0.7
            with torch.no_grad():
                mean = obs @ w
                eps = torch.randn_like(mean) * sigma
                a = torch.cat([mean + eps, mean - eps])
                before = Normal(state @ w, sigma).log_prob(a).sum(-1)
            az = a.numpy()
            if adapt:
                az = np.column_stack([np.tile(x @ previous, (2, 1)), az])
            rows = bench.batch(
                ex,
                jobs + jobs,
                np.tile(x @ sweep, (2, 1)),
                np.tile(base.project(x, blend), (2, 1)),
                az,
            )
            values = torch.tensor([score(r) for r in rows], dtype=torch.float32).view(
                2, -1
            )
            adv = (values - values.mean(0)).clamp(-2.5, 2.5).flatten()
            adv /= adv.std().clamp(min=0.22)
            for _ in range(5):
                logp = Normal(state @ w, sigma).log_prob(a).sum(-1) - before
                ratio = logp.exp()
                if (ratio - 1 - logp).mean().item() > 0.045:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.012 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--reentry", action="store_true")
    parser.add_argument("--release", action="store_true")
    train(**vars(parser.parse_args()))
