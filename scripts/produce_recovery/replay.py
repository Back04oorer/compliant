"""One shadow decision on each recorded r7 pre-swing state. No counterfactual motion."""

import json
from collections import Counter

import mujoco as mj
import numpy as np

from scripts.produce_refeed.diagnose import LOG, attempts
from sim.piper_fast_grasp import produce_recovery as p


def run():
    a = p.Recovery.trained()
    weights = p.load()
    rows = []
    for group, _ in attempts(LOG):
        k = next(i for i, r in enumerate(group) if r["phase"] == "swing")
        r = group[k]
        n = r["fruit"]
        a.configure(None, p.Policy(weights), None)
        a.ticks = k
        a.locked = (np.array(r["pose"])[:3, 3], 0.0)
        a.d.qpos[a.pos] = r["q_in"]
        a.d.qvel[a.vel] = r["policy_qd"]
        a.d.qpos[a.fingers] = np.array([0.5, -0.5]) * r["width_in"]
        a.width = group[k - 1]["target"][7]
        a.grip_history.extend(
            (x["width_in"], x["feedback"]["effort"]) for x in group[k - 5 : k + 1]
        )
        mj.mj_forward(a.m, a.d)
        action = p.LABELS[a.decide(n)]
        # Only for independent grouping after the neural decision.
        load = np.median([abs(x["feedback"]["effort"]) for x in group[k + 15 : k + 26]])
        rows.append(
            {
                "session": r["session"],
                "attempt": r["attempt"],
                "name": n,
                "decision": action,
                "permitted": bool(a.release_permitted(n)),
                "later_low_load": bool(load < 0.30),
            }
        )
    return rows


if __name__ == "__main__":
    rows = run()
    (p.OUT / "replay.json").write_text(json.dumps(rows, indent=2))
    for low in [False, True]:
        print(
            "later low load",
            low,
            Counter(
                (r["decision"], r["permitted"])
                for r in rows
                if r["later_low_load"] == low
            ),
        )
