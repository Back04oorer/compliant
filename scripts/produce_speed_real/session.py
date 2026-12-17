"""Replay a saved Legion trial with measured inputs. No device or network I/O."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim.piper_fast_grasp.produce_banana import Banana
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_vision import Track

OUT = Path("outputs/toss_audit")
LOG = OUT / "20261216_170318_50d30097_0.jsonl"


def attempts(path=LOG):
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "target_accepted":
            rows.append(row)
        if row["event"] == "mit_confirmed":
            yield rows, row
            rows = []


def replay(actor, rows, end):
    first = rows[0]
    actor.attenuated = 0
    if first["phase"] == "transfer":
        actor.resume = np.array(first["q_in"])
    lock = Lock(
        first["fruit"],
        Track(first["uid"], np.array(first["pose"]), 0.0, 2),
        first["mesh_dz"],
    )
    actor.begin(lock, [*first["q_in"], first["width_in"]])
    delta = []
    for row in rows:
        state = SimpleNamespace(
            q=row["q_in"], qd=row["policy_qd"], width=row["width_in"]
        )
        phase, target, _gap = actor.next_target(state)
        if row["phase"] != phase:
            raise ValueError((row["action_id"], row["phase"], phase))
        delta.append(np.abs(np.subtract(target, row["target"])))
    print(first["fruit"], len(rows), "max command difference", np.max(delta, axis=0))
    if actor.next_target(SimpleNamespace(**end["feedback"])) is not None:
        raise ValueError("unexpected extra command")
    return actor.timing, np.max(delta, axis=0)


if __name__ == "__main__":
    for rows, end in attempts():
        print(replay(Banana(), rows, end))
