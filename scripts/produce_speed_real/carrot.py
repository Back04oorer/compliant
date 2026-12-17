"""Same pose and counterfactual carrot shapes with feedback lag and jitter."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.banana_retry import train as ppo
from scripts.banana_retry.recording import model, replay
from scripts.banana_retry.rollout import Experiment
from sim.piper_fast_grasp.produce_uplift import Uplift

from .session import OUT, attempts

LOG = OUT / "20261216_170731_695d7f25_0.jsonl"
SHAPES = [
    (1, 0.78, 0.65),
    (0.95, 0.72, 0.62),
    (1, 0.84, 0.69),
    (0.9, 0.88, 0.72),
    (1, 1, 1),
    (0.94, 0.68, 0.59),
]


def cases():
    return [rows for rows, _ in attempts(LOG) if rows[0]["fruit"] == "carrot"]


def init_lemon():
    from .compare import LOG as first
    from .compare import SHAPE

    global envs
    rows = list(attempts(first))[1][0]
    a = Uplift(OUT / "feedback/swing_160.npz")
    a.lemon_end = 44
    envs = [Experiment(rows=rows, actor=a, shapes=SHAPE["lemon"])]


def init():
    global envs
    envs = [Experiment(rows=r, actor=Uplift(None), shapes=SHAPES) for r in cases()]


def run(job):
    seed, shape, param = job
    return envs[seed % len(envs)].trial(param, seed, shape, short=True)


def check():
    init()
    for env in envs:
        for i, shape in enumerate(SHAPES):
            t = model(shape=shape, name="carrot", floor=0.0045 if i != 4 else 0.002)
            print(i, replay(t, env.rows), env.trial(np.zeros(8), shape=i), flush=True)
            print(
                "early",
                env.trial([4, 0, 0, -30, -12, -12, -6, -6], shape=i),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    if "lemon" in sys.argv:
        scale = np.array([4.0, 3.0, 1.5, 7.0, 8.0, 11.0, 11.0, 11.0])
        directory, init_worker, count = "lemon", init_lemon, 60
    elif "train" in sys.argv:
        scale = np.array([9.0, 3.0, 1.5, 36.0, 18.0, 16.0, 13.0, 12.0])
        directory, init_worker, count = "carrot", init, 80
    else:
        check()
        raise SystemExit
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("fork"), initializer=init_worker
    ) as pool:
        ppo.fit(pool, count, trial=run, scale=scale, out=OUT / directory)
