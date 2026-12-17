"""PPO on small, posture-dependent first-layer biases for difficult grasps."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import produce_speed_train as tr
from .produce_speed import OUT, condition, edge_features


def init(path):
    global model
    tr.init()
    model = tr.direct.load(path)


def trial(job):
    index, bias = job
    row = tr.states[index]
    t = tr.table
    q = row[6 + t.pos]
    policy = condition(model, q, int(row[1]))
    policy["0.bias"] = model["0.bias"] + bias.astype(np.float32)
    score, high, peak = t.trial(row, np.zeros_like(model["context"][0]), policy)
    return score + 7 * high, high, peak


def train(pool, args):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    model = tr.direct.load(args.start)
    states = np.load(OUT / "states.npy")
    pos = tr.Training().pos
    features = np.stack([edge_features(row[6 + pos]) for row in states])
    # Use a low-rank basis from the already trained proprioception weights.
    basis = model["0.weight"][:, 4:21] * np.repeat([0.13, 0.09, 0.17], [7, 7, 3])
    bins = []
    for j in range(8):
        ids = np.flatnonzero(
            (states[:, 1] == j % 4)
            & (features[:, j // 4] > 0.04)
            & (states[:, 0] < 970260)
        )
        bins.append(ids[np.argsort(-features[ids, j // 4])])

    def evaluate(j, mu):
        ids = bins[j]
        choice = [(i, features[i, j // 4] * (basis @ mu)) for i in ids]
        scores, high, peak = map(np.array, zip(*pool.map(trial, choice)))
        # Reward clearing the most extended state as well as nearby states.
        rank = (
            int(peak.max() <= 4.65),
            float(high.mean() + 0.25 * high[0] + 0.015 * scores.mean()),
        )
        return rank, [
            int(high.sum()),
            len(ids),
            bool(high[0]),
            round(float(peak.max()), 3),
        ]

    start = np.zeros((8, 17))
    best = []
    diagnostics = []
    for j, ids in enumerate(bins):
        rank, info = evaluate(j, start[j])
        # Initialize the policy search from a feasible region if the mean fails.
        if not info[2]:
            candidates = rng.normal(size=(192, 17)) * rng.uniform(0.2, 1.35, (192, 1))
            i = ids[0]
            rewards = list(
                pool.map(
                    trial, [(i, features[i, j // 4] * (basis @ a)) for a in candidates]
                )
            )
            for k in np.argsort([v[0] for v in rewards])[-3:]:
                candidate = candidates[k]
                r, d = evaluate(j, candidate)
                if r > rank:
                    start[j], rank, info = candidate, r, d
        best.append(rank)
        diagnostics.append(info)
    selected = start.copy()
    theta = torch.nn.Parameter(torch.tensor(start))
    opt = torch.optim.Adam([theta], lr=0.016)
    for step in range(args.steps + 1):
        mu = theta.detach().numpy().copy()
        if step % 10 == 0 or step == args.steps:
            for j in range(8):
                r, d = evaluate(j, mu[j])
                if r > best[j]:
                    selected[j], best[j], diagnostics[j] = mu[j], r, d
            print(json.dumps({"step": step, "groups": diagnostics}), flush=True)
            modulation = (selected @ basis.T).reshape(2, 4, -1)
            np.savez(args.out / "selected.npz", **model, modulation=modulation)
            (args.out / "selection.json").write_text(json.dumps(diagnostics))
        if step == args.steps:
            break
        std = 0.14 - 0.095 * step / args.steps
        noise = rng.normal(size=(2, 8, 17)) * std
        jobs = []
        for k in range(2):
            for j, ids in enumerate(bins):
                i = rng.choice(ids) if k or step % 2 else ids[0]
                for sign in (1.0, -1.0):
                    jobs.append(
                        (
                            i,
                            features[i, j // 4]
                            * (basis @ (mu[j] + sign * noise[k, j])),
                        )
                    )
        scores = np.array([x[0] for x in pool.map(trial, jobs)]).reshape(2, 8, 2)
        diff = np.clip(scores[:, :, 0] - scores[:, :, 1], -8.0, 8.0)
        adv = torch.tensor(np.stack([diff, -diff])) / max(0.4, diff.std())
        actions = torch.tensor(np.stack([noise, -noise]))
        for _ in range(4):
            shift = theta - torch.tensor(mu)
            ratio = torch.exp(((actions - 0.5 * shift) * shift).sum(-1) / std**2)
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path, default=OUT / "v4" / "selected.npz")
    p.add_argument("--seed", type=int, default=4771)
    p.add_argument("--steps", type=int, default=90)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str))
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("fork"), initializer=init, initargs=(args.start,)
    ) as pool:
        train(pool, args)
