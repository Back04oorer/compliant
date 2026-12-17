"""Check historical width and effort evidence only, not a counterfactual grasp."""
import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np

from sim.piper_fast_grasp.legion_live import GripCheck
from sim.piper_fast_grasp.mit_fp_vision import plant
from sim.piper_fast_grasp.mit_student import tip_kinematics


def evaluate(env, group, name, accepted, stop):
    gate = GripCheck()
    start = None
    # Freeze the arm pose at the first hold. The actual recordings lifted
    # before contact, so only assess the observed jaw signals here.
    for r in accepted:
        state = SimpleNamespace(q=r["q_in"], width=r["width_in"], effort=r["effort_in"])
        env.reference.qpos[env.qa] = state.q
        env.reference.qpos[env.fingers] = [.5*state.width,-.5*state.width]
        tip_kinematics(env)
        tip = env.reference.site_xpos[env.tip].copy() if gate.hold is None else gate.tip
        result = np.array(r["action"]), np.array(r["ik_target"]), np.stack([tip, tip])
        now = r["monotonic"]
        _, goal, _ = gate.apply(result, state, tip[2]-env.surface, False, now)
        if gate.confirmed:
            break
        if gate.hold is not None:
            if start is None:
                start = now
                width = 1000*state.width
                step = r["action_id"]
            np.testing.assert_array_equal(goal[:7],gate.hold)
            assert goal[7] == r["ik_target"][7]
    if start is None:
        raise ValueError("No low lift request")
    delay = f"{1000*(now-start):.0f} ms" if gate.confirmed else "no evidence"
    print(group, name, step, f"{width:.2f} mm", delay, stop["reason"])


if __name__ == "__main__":
    env = plant()
    for line in gzip.open(sys.argv[1]):
        group, name, r = json.loads(line)
        if r["event"] == "mit_started":
            accepted = []
        elif r["event"] == "target_accepted":
            accepted.append(r)
        elif r["event"] == "mit_confirmed" and accepted:
            evaluate(env, group, name, accepted, r)
            accepted = []
