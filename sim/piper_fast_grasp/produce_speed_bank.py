"""Collect measured post-grasp states from complete, unreset relay sequences."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .produce_relay import Feeder, ppo, run
from .produce_speed import BASE, OUT, Relay, SpeedEnvelope, fast


class Collector(SpeedEnvelope, Relay):
    attenuated = 0

    def pick_throw(self, name, params):
        commands = super().pick_throw(name, params)
        for _ in range(51):
            yield next(commands)
        d = self.d
        self.bank.append(
            [
                self.group,
                self.clock,
                self.width,
                self.delayed,
                self.lock[0][2],
                *d.qpos,
                *d.qvel,
                *d.ctrl,
                *d.qacc_warmstart,
            ]
        )
        yield from commands


def collect(seed):
    t = Collector(seed, BASE)
    t.bank = []
    try:
        list(run(t, Feeder(ppo.NAMES, 6)))
    except (RuntimeError, fast.SpeedLimit):
        # A failing swing is precisely the state we need for training.
        pass
    finally:
        t.steps.close()
        t.frame = t.observe = None
    return t.bank


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", type=int, default=280)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = [951042, 951073, *range(970000, 970000 + args.sessions)]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("fork")) as pool:
        rows = np.array(
            [
                [seed, *r]
                for seed, bank in zip(seeds, pool.map(collect, seeds))
                for r in bank
            ]
        )
    np.save(OUT / "states.npy", rows)
    print(rows.shape)
