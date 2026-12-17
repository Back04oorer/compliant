"""Offline acceptance checks. No camera, CAN, ROS node, homing, or physical sender."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import time

import numpy as np


def check_bridge():
    # Run with the system ROS interpreter. Only serialize a temporary MCAP.
    from dataclasses import dataclass
    from io import StringIO
    from tempfile import TemporaryDirectory
    import student_policy_bridge as bridge
    import legion_results as results

    @dataclass
    class Snapshot:
        q: list
        qd: list
        stamp: float
        joint_stamp: float
        width: float = .076
        ready: bool = True

    q = [.329, .392446, .041983, 1.641051, .156264, .334695, 1.078975]
    sent = []

    def read():
        now = time.monotonic()
        return Snapshot(q, [0.]*7, now, now-.004)

    def fake_send(target, stamp, state, *, mode):
        assert mode == "direct_mit" and target == q+[.076]
        sent.append(mode)
        return True

    start = dict(op="start", phase="step", profile="mit_sysid_121443_v5", control_hz=100)
    target = dict(op="target", target=q+[.076], image_time=1., action_id=1, compliance={"yielding":False})
    pause = dict(op="hold", reason="paused", keep_target=True)
    requests = [start, target, pause, dict(start, phase="run"), dict(target, action_id=2), pause,
                dict(op="observe", status="Measured lift >=200 mm for 1 s")]
    src = StringIO("".join(json.dumps(r)+"\n" for r in requests))
    out = StringIO()
    log = bridge.trial_log
    with TemporaryDirectory() as tmp, patch.dict(os.environ, BRIAN_STUDENT_TOPCAM="centered"), \
            patch.object(bridge, "trial_log", lambda _: log(Path(tmp))):
        bridge.policy_pipe(read, fake_send, src, out)
        assert len(sent) == 6
        replies = out.getvalue().splitlines()
        assert replies[0] == "READY"
        receipt = json.loads(replies[2])["result"]
        folder, = Path(tmp).iterdir()
        events = list(results.rows(folder))
        accepted = next(r for r in events if r["event"]=="target_accepted")
        assert receipt["ack"] == accepted["monotonic"]
        assert receipt["joint_stamp"] == accepted["feedback"]["joint_stamp"]
        assert receipt["target"] == target["target"] and receipt["action_id"] == 1
        trial, = results.trials(events)
        assert trial["passed"] and trial["run"] and trial["steps"] == 2
        split = list(results.trials(events + [dict(event="return_finished", arrived=True),
                      dict(event="mit_started", phase="step"), dict(event="return_finished", arrived=True),
                      dict(event="mit_started", phase="run"), dict(event="fault", reason="test")]))
        assert len(split)==3 and not split[1]["run"] and split[2]["run"] and not split[2]["passed"]
        print("Mock bridge and temporary MCAP OK, matching timestamp, target, N/G, return and fault accounting")


def denied(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def check_grip():
    from sim.piper_fast_grasp.legion_live import GripCheck
    state = SimpleNamespace(q=np.zeros(7), width=.048, effort=-.1)
    result = (np.array([0., 0., .01, 0., -.6]), np.r_[np.full(7,.01),.02],
              np.array([[0.,0.,.024],[0.,0.,.034]]))
    gate = GripCheck()
    assert gate.apply(result,state,.022,True,0.) is result
    assert gate.apply(result,state,.050,False,0.) is result
    def check(t):
        _, goal, tips = gate.apply(result,state,.022,False,t)
        assert np.array_equal(goal[:7],np.zeros(7)) and goal[7] == result[1][7]
        assert np.array_equal(tips[0],tips[1])
    check(0.)
    state.q[0] = .001
    state.width, state.effort = .039,-1.
    check(.05)
    state.effort = -.1
    check(.06)
    state.effort = -.9
    check(.07)
    assert gate.apply(result,state,.022,False,.08) is result and gate.confirmed
    state.q[0] = 0
    state.effort = -.1
    gate = GripCheck()
    check(0.)
    denied(lambda: check(.30))
    state.width = .034
    denied(lambda: check(.09))
    state.width = .038
    state.effort = float("nan")
    denied(lambda: check(.09))
    state.effort = -.9
    denied(lambda: gate.apply(result,state,.022,True,.09))
    moved = (*result[:2],result[2]+[.012,0.,0.])
    denied(lambda: gate.apply(moved,state,.022,False,.09))
    print("Grip check OK: hold, dropout, confirmation, timeout, empty, invalid effort, displacement")


def check_controller(*, vision=False):
    import torch
    from sim.piper_fast_grasp import legion_live as live, student_trial as st
    base = Path("outputs/pose_student/topcam_center_20x30_02/fit/student.pt")
    check_grip()
    ctrl = live.LegionStudent(base)
    if vision:
        # Run this switch in a separate test process, just as the GPU tracker
        # changes defaults in another thread AFTER the offline preflight.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(torch.set_default_tensor_type, "torch.cuda.FloatTensor").result()
        assert torch.zeros(1).is_cuda
    else:
        # CPU-only CI can catch unqualified allocations without a GPU.
        torch.set_default_device("meta")
    e = ctrl.env
    area = SimpleNamespace(center=np.r_[e.layout_center, e.surface+.020], half_span=e.layout_half_span)
    pose = np.r_[area.center, 1., 0., 0., 0.]
    state = SimpleNamespace(q=e.start_joints, qd=np.zeros(7), width=.076, ready=True,
                            stamp=10., joint_stamp=10., effort=0.)
    clock = SimpleNamespace(now=10.)
    clock.monotonic = lambda: clock.now
    events = []
    skip = False

    def rpc(op, **r):
        events.append((op,r))
        if op == "start":
            assert r["phase"] in ("step","run")
            return [*state.q, state.width]
        if op == "target":
            if skip:
                return "wait_for_pose"
            return dict(q=state.q, qd=state.qd, width=state.width, target=r["target"],
                        action_id=r["action_id"], ack=clock.now, joint_stamp=clock.now-.005)

    with patch.object(live,"time",clock), patch.object(st,"time",clock):
        trial = st.StudentTrial(ctrl, area, rpc)
        for _ in range(6):
            ctrl.predict(state, pose)
        assert not ctrl.live and ctrl.progress is None and not ctrl.sensor.history
        state.joint_stamp = None
        denied(lambda: trial.start("run", state, pose, clock.now))
        assert not events
        state.joint_stamp = clock.now
        trial.start("step", state, pose, clock.now)
        assert ctrl.sensor.force.device.type == "cpu"
        assert not ctrl.sensor.history

        def tick():
            clock.now += .01
            state.stamp = state.joint_stamp = clock.now
            trial.tick(state, pose, clock.now)

        for _ in range(11):
            tick()
        assert trial.mode == "idle" and not ctrl.live and not ctrl.sensor.history
        assert len([r for op,r in events if op=="target"]) == 10 and events[-1][0]=="hold"
        trial.start("run", state, pose, clock.now)
        assert ctrl.response.force.device.type == "cpu"
        tick()
        assert len(ctrl.sensor.history) == 1
        skip = True
        denied(tick)
        assert len(ctrl.sensor.history) == 1
        trial.stop("skip", terminal=True)
        assert events[-1] == ("hold", dict(reason="skip",keep_target=False))
        assert trial.mode == "done" and not ctrl.sensor.history
        ctrl.progress = None
        skip = False
        trial = st.StudentTrial(ctrl, area, rpc)
        trial.start("run", state, pose, clock.now)
        tick()
        clock.now += .06
        before = len(events)
        denied(tick)
        assert len(events) == before
        trial.stop("stale", terminal=True)
        ctrl.progress = None
        trial = st.StudentTrial(ctrl, area, rpc)
        trial.start("run", state, pose, clock.now)
        tick()
        ctrl.yielding = True
        denied(lambda: trial.wait_for_pose(clock.now))
        trial.stop("vision", terminal=True)
        assert not ctrl.live and not events[-1][1]["keep_target"]
        ctrl.yielding = True
        zero = np.zeros((2,3))
        ctrl.limit_response(zero, 1.)
        denied(lambda: ctrl.limit_response(zero, 1.751))
        denied(lambda: ctrl.limit_response(zero+.04, 1.2))
        ctrl.end()

    s = ctrl.sensor
    target = np.r_[state.q, state.width]
    data = dict(q=state.q, qd=state.qd, target=target, width=state.width, action_id=1,
                joint_stamp=1., ack=1.005)
    for bad in (None, {}, dict(data, action_id=2), dict(data, joint_stamp=.91),
                dict(data, ack=1.02), dict(data, target=target+.001), dict(data, qd=[np.nan]*7)):
        denied(lambda: s.consume(bad, 1, target, 1.006))
    assert not s.history
    s.consume(data, 1, target, 1.006)
    denied(lambda: s.consume(data, 1, target, 1.007))
    # Repeated positions are allowed. A repeated encoder timestamp invalidates its window.
    for j in range(1,6):
        t = .010*j+1.
        s.consume(dict(data, joint_stamp=t, ack=t+.005), 1, target, t+.006)
    assert s.valid
    s.consume(dict(data, joint_stamp=t, ack=t+.010), 1, target, t+.011)
    assert not s.valid and not s.force.any()
    s.clear()
    elapsed = []
    for j in range(160):
        t = .010*j+1.
        before = time.perf_counter()
        s.consume(dict(data, joint_stamp=t, ack=t+.005), 1, target, t+.006)
        elapsed.append(1000*(time.perf_counter()-before))
    print("Offline controller OK, N/G, stale/drop/duplicate/timing/vision/travel guards. Observer P50/95/99 ms",
          np.round(np.percentile(elapsed[10:], [50,95,99]),3))


if __name__ == "__main__":
    if sys.argv[1:] == ["--bridge"]:
        check_bridge()
    elif sys.argv[1:] == ["--vision"]:
        check_controller(vision=True)
    elif len(sys.argv) == 1:
        check_controller()
    else:
        raise SystemExit(2)
