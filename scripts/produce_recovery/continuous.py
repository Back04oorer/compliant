"""One continuous MuJoCo scene. Feed a new prop only between complete throws."""

import json
from types import SimpleNamespace

import numpy as np

from sim.piper_fast_grasp.produce_recovery import LABELS, NAMES, OUT
from sim.piper_fast_grasp.produce_recovery_loop import FreshView, Session
from sim.piper_fast_grasp.produce_refeed_check import RefeedBench, Table
from sim.piper_fast_grasp.produce_side_check import LOCK_Z
from sim.piper_fast_grasp.produce_side_limits import check_position, check_speed


def see(vision, t, name, bias=0.0):
    obj = t.d.body(name)
    pose = np.eye(4)
    pose[:3, :3] = obj.xmat.reshape(3, 3)
    pose[:3, 3] = [*obj.xpos[:2], LOCK_Z[name]]
    pose[1, 3] += bias
    view = SimpleNamespace(
        labels={name: "FP 3D"},
        poses={name: pose},
        count={name: 1},
        models=SimpleNamespace(support={name: 0.0}),
    )
    vision.update(view, t.d.time, t.d.time)


def check(count=60):
    vision = FreshView()
    session = Session(vision)
    a = session.actor
    sim = RefeedBench(a.limits)
    sim.setup({})
    t = sim.table
    hold = t.home, 0.076
    records = []
    for i in range(count):
        name = NAMES[i % 3]
        t.placements[name] = np.array(
            [[-0.38, -0.41, -0.425][i % 3], 0.035 if i % 2 else -0.02, 0.0]
        )
        Table.place(t, name)
        for j in range(30):
            t.tick(*hold)
            if j > 15 and j % 4 == 0:
                # Deliberately corrupt some initial observations, never the actor.
                see(vision, t, name, -0.091 if i % 5 == 1 else 0.0)
        lock = vision.lock(name)
        if not session.start(lock, t.d.time, go=i == 0):
            raise RuntimeError(("paused", i))
        sim.held_lift = sim.ratio = 0.0
        sim.origin = sim.impact = None
        sim.name = name
        sim.z = t.d.body(name).xipos[2]
        sim.monitor = True
        state = sim.read()
        a.begin(lock, [*state.q, state.width])
        previous = np.array(state.qd)
        for step in range(1100):
            state = sim.read()
            a.effort = state.effort
            raw = np.array(state.qd)
            state.qd = a.velocity_input(raw, previous)
            previous = raw
            check_speed(state.qd, "估计")
            target = a.next_target(state)
            if target is None:
                break
            phase, command, _ = target
            if not step:
                assert phase == ("transfer" if i else "approach")
            check_position(command[:7], "指令", a.limits)
            t.tick(command[:7], command[7])
            if phase == "observe" and step % 4 == 0:
                see(vision, t, name)
        state = sim.read()
        hold = (state.q, state.width)
        for _ in range(45):
            t.tick(*hold)
        sim.monitor = False
        a.resume = np.array(hold[0])
        session.completed(t.d.time)
        if a.status != "swing" or sim.held_lift < 0.07 or sim.impact is None:
            raise RuntimeError((i, a.status, sim.held_lift))
        records.append(
            {
                "index": i,
                "fruit": name,
                "peak": sim.ratio,
                "distance": float(sim.origin[1] - sim.impact[1]),
                "decisions": [LABELS[r[2]] for r in a.policy.trace],
                "fresh": list(a.fresh),
            }
        )
        prop = t.d.joint(name + "_free")
        prop.qpos[:3] = [3.0, 2.0, -2.0]
        prop.qvel[:] = 0.0
    assert session.cycles == count and not session.start(None, t.d.time)
    t.placements["banana"] = np.array([-0.39, -0.03, 0.0])
    Table.place(t, "banana")
    for j in range(30):
        t.tick(*hold)
        if j > 15 and j % 4 == 0:
            see(vision, t, "banana")
    lock = vision.lock("banana")
    assert lock and not session.start(lock, t.d.time)
    assert session.start(lock, t.d.time, go=True)
    return records


if __name__ == "__main__":
    rows = check()
    (OUT / "continuous.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), sum(bool(r["fresh"]) for r in rows), max(r["peak"] for r in rows))
