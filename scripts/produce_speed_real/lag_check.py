"""Offline sensitivity to the encoder differencing interval. No device I/O."""

import json
from collections import deque
from threading import Event
from time import monotonic

import numpy as np

from sim.piper_fast_grasp.produce_fast import SpeedLimit
from sim.piper_fast_grasp.produce_rhythm import sample
from sim.piper_fast_grasp.produce_speed_check import Bench, Measured


def replay(milliseconds, seed=None):
    rng = np.random.default_rng(seed)
    actor = Measured()
    order = (
        ("carrot", "banana", "lemon")
        if seed is None
        else rng.permutation(["banana", "carrot", "lemon"]).tolist()
    )
    sim = Bench(order[0])
    t = sim.table
    step = t.advance
    history = deque(maxlen=milliseconds)
    quantum = np.pi / 180000
    assert np.isclose(t.m.opt.timestep, 0.001)

    def advance():
        step()
        history.extend(t.speeds.copy())

    def read():
        state = sim.read()
        if len(history) == milliseconds:
            # Integrate the per-ms velocities to reconstruct the earlier encoder.
            q = np.asarray(state.q)
            prev = q - np.sum(history, axis=0) * 0.001
            state.qd = (
                (np.rint(q / quantum) - np.rint(prev / quantum))
                * quantum
                * 1000
                / milliseconds
            ).tolist()
            state.q = (np.rint(q / quantum) * quantum).tolist()
        return state

    t.advance = advance
    for i, name in enumerate(order):
        lock = sim.supply(name, i, None if seed is None else sample(name, rng))
        t.peak = 0.0
        try:
            report = actor.execute(lock, read, sim, monotonic, Event(), pace=False)
            result = sim.result()
            yield {
                "ms": milliseconds,
                "feedback": round(report["peak_rad_s"], 3),
                **result,
            }
        except (RuntimeError, ValueError, SpeedLimit) as exc:
            yield {"ms": milliseconds, "name": name, "error": repr(exc)}
            break


if __name__ == "__main__":
    for size in (25, 26, 28, 30, 35, 40):
        for row in replay(size):
            print(json.dumps(row, allow_nan=False))
