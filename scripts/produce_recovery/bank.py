"""Collect measurement windows from the simulator for the initial PPO curriculum."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import episodes as e
from .episodes import p


class Scan:
    def __init__(self):
        self.trace = []
        self.ready = []
        self.actions = iter(
            [p.PRESS] * 9 + [p.OPEN, p.LIFT, p.PICK] + [p.PRESS] * 9 + [p.PAUSE]
        )

    def choose(self, x, mask):
        a = next(self.actions, p.PAUSE)
        self.trace.append([x, mask, a, 0.0, 0.0])
        self.ready.append(e.b.a.release_permitted(self.name))
        return a


def collect(i):
    seed = 1523100 + i
    mode = ["normal", "normal", "moved", "blocked", "shift", "moved", "normal"][i % 7]
    scan = Scan()
    scan.name = p.NAMES[i % 3]
    r, s = e.run(seed, mode, scan, [0.0, 0.2, 0.45, 0.9, 0.0][i % 5])
    if len(scan.trace) != 22 or r["hit"]:
        return
    x, m, *_ = zip(*scan.trace)
    contacts = {tick: count for tick, count, _ in s}
    grip = np.array([contacts.get(t - 1, 0) == 2 for t in r["stamps"]])
    return np.array(x), np.array(m), np.array(scan.ready), grip


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=e.init
    ) as pool:
        rows = [
            row for row in pool.map(collect, range(840), chunksize=2) if row is not None
        ]
    xs, ms, ok, contact = map(np.array, zip(*rows))
    print(xs.shape, ok.sum(0), contact.sum(0))
    np.savez(p.OUT / "curriculum.npz", x=xs, mask=ms, ok=ok, contact=contact)
