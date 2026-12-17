"""Simulator-only expanded pickup. The primary scene has no tray or wall."""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from scripts.produce_retry import policy as retry
from scripts.produce_wrist.policy import ANGLES
from sim.piper_fast_grasp import produce_flow as flow

from . import survey as s

SHAPE = (14, 5)


def region(xy, yaw, center=None, half=None):
    x, y = xy
    return bool(
        np.isfinite(yaw)
        and -0.56 <= x <= -0.26
        and -0.215 <= y <= 0.185
        and np.hypot(x, y) <= 0.55
    )


def clear_pick(self, name, params):
    # Same 51 inferences as Flow.pick_throw before the independent Side swing.
    # Test the unclipped centre in the open scene and in a separate tray audit.
    xyz, yaw = flow.ppo.pose(self, name)
    dx, dy, dz = params[:3]
    c, sn = np.cos(yaw), np.sin(yaw)
    center = xyz + [c * dx - sn * dy, sn * dx + c * dy, dz]
    for phase, n in (("descend", 23), ("close", 28)):
        for i in range(n):
            yield (
                phase,
                *flow.direct.Direct.act(self, name, phase, i, center, self.angle),
            )


def state(obs, ref):
    x, y, c, sn, cc, ss, b, k, l = obs
    a = ref[0]
    # Smooth features of the initial vision lock, no state from the simulator.
    lat = y * 0.75
    return np.array(
        [
            1,
            x,
            y * 0.75,
            c * 0.4,
            sn * 0.4,
            cc * 0.6,
            ss * 0.6,
            b,
            k,
            l,
            np.sin(a),
            np.cos(a),
            l * np.sin(a),
            x * x,
        ],
        np.float32,
    ) * min(1.2, lat**4)


class Adapt:
    def __init__(self, base, matrix, action):
        self.base, self.matrix, self.action = base, matrix, action
        self.x = None

    def __call__(self, obs):
        ref = self.base(obs)
        x = state(obs, ref)
        if self.x is None:
            self.x = x
            z = self.action if self.action is not None else x @ self.matrix
        else:
            z = x @ self.matrix
        out = ref.copy()
        out[[0, 7, 8, 6, 5]] += np.tanh(z) * [0.42, 0.70, 0.90, 0.50, 0.32]
        out[0] = np.clip(out[0], ANGLES[0], ANGLES[-1])
        return out


def run(arg, *, clear_center=True):
    task, gate, head, action = arg
    a = s.smooth.actor
    selector = Adapt(a.select, head, action)
    with (
        patch.object(retry, "inside", gate),
        patch.object(a, "select", selector),
        patch.object(flow.Flow, "pick_throw", clear_pick)
        if clear_center
        else nullcontext(),
    ):
        r = s.trial((task, gate))
    if action is not None:
        return r, selector.x
    return r


def batch(ex, tasks, head=None, gate=region, actions=None):
    if actions is None:
        actions = [None] * len(tasks)
    if head is None:
        head = np.zeros(SHAPE)
    return list(
        ex.map(
            run,
            ((t, gate, head, z) for t, z in zip(tasks, actions, strict=True)),
            chunksize=1,
        )
    )


def save(label, rs):
    with (s.OUT / f"{label}.jsonl").open("w") as f:
        for r in rs:
            print(
                s.json.dumps(r, allow_nan=False, default=lambda x: x.tolist()), file=f
            )


def pool(n=9):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(
        n, mp_context=mp.get_context("spawn"), initializer=s.init
    )


if __name__ == "__main__":
    from .edges import expanded, sample

    tasks = s.bench.base.base.b.prepare(sample(600, 88529, 252000000)[:1200])
    with pool() as ex:
        # The lateral bands are the same 1,200 development episodes as r20.
        rs = batch(ex, tasks, gate=expanded)
    save("free", rs)
    for part in (rs[:600], rs[600:]):
        print(len(part), sum(r["ok"] for r in part), sum(r["hard"] for r in part))
