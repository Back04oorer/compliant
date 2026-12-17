"""Execute only inside a verified r19 package, using an in-memory MuJoCo plant."""

import json
import sys
from time import monotonic, sleep
from unittest.mock import patch

import mujoco as mj
import numpy as np
from sim.piper_fast_grasp.produce_probe_check import SCENE, RefeedBench, frame

from scripts.produce_rate.control import DualRate
from sim.piper_fast_grasp import produce_probe_session as sessions
from sim.piper_fast_grasp.produce_side import BUDGET
from sim.piper_fast_grasp.produce_side_limits import check_position, check_speed
from sim.piper_fast_grasp.produce_toss import FINGERS


class SimActor(DualRate, sessions.MeasuredProbe):
    settings = (0.5, 0.0)

    def execute(self, *args, **kwargs):
        raise RuntimeError("offline only")


def run(pace):
    with patch.object(sessions, "MeasuredProbe", SimActor):
        loop = sessions.ProbeSession()
    a = loop.actor
    sim = RefeedBench(a.limits)
    sim.setup(SCENE)
    t = sim.table
    loop.arm_run(monotonic())
    intervals = []
    calc = []
    for i, name in enumerate(SCENE):
        for _ in range(4):
            view = frame(t, list(SCENE)[i:])
            lock = loop.observe(
                view, monotonic(), monotonic(), a.read_checked(sim.read)
            )
        assert lock is not None and name == lock.name and loop.start(lock, monotonic())
        state = a.read_checked(sim.read)
        a.current = lock
        a.previous_stamp = -np.inf
        a.begin(lock, [*state.q, state.width])
        times = []
        last = state.width
        rate = 0.005
        held = 0.0
        z0 = t.d.body(name).xipos[2]
        release = None
        landed = False
        start = monotonic()
        for j in range(2000):
            deadline = start + j * rate
            if pace:
                sleep(max(0.0, deadline - monotonic()))
            before = monotonic()
            state = a.read_checked(sim.read)
            state.q = np.array(state.q)
            state.qd = a.velocity_input(np.array(state.qd), None)
            check_speed(state.qd, "estimate")
            cmd = a.next_target(state)
            if cmd is None:
                break
            phase, target, gap = cmd
            live = a.applied[-1]
            check_position(live[:7], "sim target", a.limits)
            if abs(live[-1] - last) > 0.0008 + 1e-8:
                raise ValueError(("jaw slew", last, live[-1]))
            last = live[-1]
            msg = json.loads(
                json.dumps(
                    {
                        "action_id": j + 1,
                        "phase": phase,
                        "target": live.tolist(),
                        "q_in": state.q.tolist(),
                        "qd_in": state.qd.tolist(),
                        "jaw_request": gap,
                    },
                    allow_nan=False,
                )
            )
            assert msg["target"] == live.tolist()
            times.append(monotonic())
            calc.append(times[-1] - before)
            # Account for the second 5 ms of the calibrated jaw delay.
            t.d.ctrl[:7] = msg["target"][:7]
            t.d.ctrl[7:] = [t.delayed / 2, -t.delayed / 2]
            t.delayed = target[-1]
            for _ in range(5):
                mj.mj_step(t.m, t.d)
                v = t.d.qvel[t.vel]
                sim.history.append(v)
                check_position(t.d.qpos[t.pos], "sim", a.limits)
                check_speed(v, "sim")
                if (abs(t.d.qfrc_actuator[t.vel]) >= BUDGET - 1e-6).any():
                    raise RuntimeError("torque")
                contact, fault = t.contacts(name)
                if fault:
                    raise RuntimeError(fault)
                if contact & FINGERS == FINGERS:
                    held = max(held, t.d.body(name).xipos[2] - z0)
                if not landed and held > 0.035:
                    if release is None and not contact:
                        release = t.d.time
                    elif release is not None and contact & FINGERS:
                        if t.d.time - release >= 0.005:
                            raise RuntimeError("recontact")
                        release = None
                    elif release is not None and contact:
                        assert "grasp_table" in contact
                        landed = True
        assert a.status == "swing" and held > 0.07 and landed
        assert len(times) == 2 * a.ticks - 2
        intervals.extend(np.diff(times))
        print(
            name,
            len(times),
            "max step mm",
            1000 * np.max(abs(np.diff(np.array(a.applied)[:, 7]))),
            flush=True,
        )
        state = sim.read()
        a.resume = np.asarray(state.q)
        a.held_at = monotonic()
        loop.completed(a.held_at)
        t.width = last
        for _ in range(45):
            t.tick(state.q, state.width)
    dt = 1000 * np.array(intervals)
    print(
        "OFFLINE",
        len(calc),
        "paced",
        pace,
        "Hz",
        1000 / np.mean(dt),
        "interval(ms) p50 p95 p99 max",
        np.percentile(dt, [50, 95, 99, 100]),
        "over 7.5ms",
        sum(dt > 7.5),
        "compute(ms)",
        1000 * np.percentile(calc, [50, 95, 99, 100]),
        flush=True,
    )


if __name__ == "__main__":
    run("--pace" in sys.argv)
