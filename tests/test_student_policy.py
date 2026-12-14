from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim.piper_fast_grasp import student_trial


@pytest.fixture
def trial_setup(monkeypatch):
    now = [5.]
    monkeypatch.setattr(student_trial, "time", SimpleNamespace(monotonic=lambda: now[0]))
    origin = np.zeros(7)
    state = SimpleNamespace(q=origin.tolist(), qd=origin.tolist(), width=.076, effort=0.,
                            ready=True, js_ready=False, stamp=now[0])
    pose = np.r_[[0., 0., .02, 1.], [0.]*3]
    calls = []
    def rpc(op, **fields):
        calls.append((op, fields))
        if op == "start":
            state.js_ready, state.ready = True, False
            return [*state.q, state.width]
        if op == "hold":
            state.js_ready, state.ready = False, True
    target = np.r_[origin+.01, .075]
    ctrl = SimpleNamespace(env=SimpleNamespace(start_joints=origin), check=lambda *x: None,
                           predict=lambda *x: (np.zeros(5), target, None), check_segment=lambda *x: None)
    trial = student_trial.StudentTrial(ctrl, None, rpc)
    def tick():
        now[0] += .02
        state.stamp = now[0]
        return trial.tick(state, pose, now[0])
    return trial, state, pose, now, calls, tick


def test_pause_discards_action_and_requires_another_key(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("step", state, pose, now[0])
    tick()
    delta = np.array(calls[-1][1]["target"])-np.r_[state.q, state.width]
    assert np.all(abs(delta) <= student_trial.MAX_A * student_trial.PERIOD**2 + 1e-10)
    trial.stop("S", keep_target=True)
    assert calls[-1] == ("hold", {"reason": "S", "keep_target": True})
    before = list(calls)
    for _ in range(10):
        tick()
    assert calls == before
    trial.start("run", state, pose, now[0])
    tick()
    assert calls[-1][1]["action_id"] == 2


@pytest.mark.parametrize("fault", ["can", "mode", "stalled"])
def test_interrupt_rejects_old_targets(trial_setup, fault):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("run", state, pose, now[0])
    tick()
    now[0] += .2 if fault == "stalled" else .02
    state.stamp = now[0]-(.2 if fault == "can" else 0.)
    state.js_ready = fault != "mode"
    before = len(calls)
    with pytest.raises(ValueError):
        trial.tick(state, pose, now[0])
    assert len(calls) == before
    trial.stop(fault, terminal=True)
    tick()
    assert calls[-1] == ("hold", {"reason": fault, "keep_target": False}) and trial.mode == "done"


@pytest.mark.parametrize("mode", ["step", "run"])
def test_late_image_skips_without_advancing_and_requires_new_frame(trial_setup, mode):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start(mode, state, pose, now[0])
    tick()
    accepted, count = trial.ref.copy(), trial.steps
    rpc = trial.rpc
    trial.rpc = lambda *a, **kw: "wait_for_pose"
    tick()  # The bridge rejects an image which was fresh at the UI.
    rejected_stamp = now[0]
    trial.rpc = rpc
    before = len(calls)
    now[0] += .02
    state.stamp = now[0]
    trial.tick(state, pose, rejected_stamp)
    trial.tick(state, pose, now[0]-.16)
    assert len(calls) == before and trial.steps == count
    np.testing.assert_array_equal(trial.ref, accepted)
    np.testing.assert_array_equal(trial.velocity, np.zeros(8))
    tick()
    assert calls[-1][0] == "target" and trial.steps == count + int(mode == "run")
    assert np.all(abs(trial.ref-accepted) <= student_trial.MAX_A * student_trial.PERIOD**2 + 1e-10)


def test_continuous_late_vision_runs_out_of_time(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("run", state, pose, now[0])
    tick()
    count = len(calls)
    for _ in range(7):
        now[0] += .02
        state.stamp = now[0]
        trial.tick(state, pose, now[0]-.17)
    now[0] += .02
    state.stamp = now[0]
    with pytest.raises(ValueError, match="150 ms"):
        trial.tick(state, pose, now[0])
    assert len(calls) == count


@pytest.mark.parametrize("drop", [False, True])
def test_measured_lift_requires_sustained_fresh_poses(trial_setup, drop):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("run", state, pose, now[0])
    pose[2] += .021
    tick()
    assert trial.mode == "run" and trial.hold_stamp is None
    pose[2] += .18
    for _ in range(40):
        tick()
    assert trial.mode == "run" and calls[-1][0] == "target"
    if drop:
        pose[2] -= .01
    for _ in range(15):
        tick()
    if drop:
        assert trial.mode == "run" and trial.hold_stamp is None
    else:
        assert trial.mode == "done" and state.ready
        assert calls[-2][1]["keep_target"] and calls[-1][0] == "observe"


def test_can_kernel_timestamps_and_velocity(monkeypatch):
    import socket
    import struct
    import time
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"dual_arm_teleop/scripts"))
    import student_feedback as sf

    reader = sf.LiveFeedback("offline")
    ids = sorted(sf.REQUIRED) + list(sf.MIT_TARGETS)
    class Bus:
        def __init__(self):
            self.frame = 0
            self.records = []
        def setsockopt(self, *args): pass
        def bind(self, address): assert address == ("offline",)
        def settimeout(self, timeout): pass
        def __enter__(self): return self
        def __exit__(self, *exc): pass
        def recvmsg(self, *args):
            cycle, offset = divmod(self.frame, len(ids))
            if offset == 0:
                self.records.append(reader.state)
            ident = ids[offset]
            if cycle >= 7 and ident in sf.MIT_TARGETS:
                ident = (0x151, *sf.JS_TARGETS, *sf.JS_TARGETS[:2])[offset-len(sf.REQUIRED)]
            if ident in sf.JOINT_IDS:
                data = struct.pack(">ii", cycle*10, cycle*10)
            elif ident == 0x151:
                data = bytes.fromhex("010103ad00000000")
            elif ident == 0x2a1:
                data = struct.pack(">6BH", 1, 0, 1 if cycle == 7 else 6, 0, 0, 0, 0)
            elif ident == 0x2a8:
                data = struct.pack(">ihBB", 76000, -700, 64, 0)
            else:
                data = bytes([0]*5+[64,0,0])
            # Generate a 10 ms source cadence independently of delivery speed.
            ns = start+cycle*10000000
            if cycle >= 11:
                ns -= 500000000
                reader.closed.set()
            level = socket.SOL_SOCKET
            kind = getattr(socket, "SO_TIMESTAMPNS", 35)
            self.frame += 1
            return sf.FRAME.pack(ident, 8, data), [(level, kind, struct.pack("@ll", *divmod(ns,10**9)))], 0, None

    bus = Bus()
    start = time.time_ns()-110000000
    monkeypatch.setattr(socket, "socket", lambda *args: bus)
    reader._listen()
    assert reader.error is None
    assert any(s and s.ready for s in bus.records)
    state = bus.records[-1]
    assert state.js_ready and state.width == .076 and state.effort == -.7
    assert np.allclose(state.qd, np.deg2rad(1.), atol=.0001)
    with pytest.raises(ValueError, match="新鲜"):
        reader.read()


@pytest.fixture
def bridge_setup(monkeypatch):
    pytest.importorskip("pinocchio")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"scripts"))
    monkeypatch.syspath_prepend(str(root/"dual_arm_teleop/scripts"))
    import student_policy_bridge as bridge
    from student_feedback import Feedback
    now = [1.]
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: now[0]))
    state = Feedback([0.]*7, [0.]*7, .04, 0., True, now[0])
    messages = []
    def publish(target, stamp, fb, *, mode):
        messages.append((mode, list(target)))
        state.ready, state.js_ready = mode == "mit", mode == "js"
    path = SimpleNamespace(sweep=lambda *args, **kw: None)
    policy = bridge.PolicyJS(lambda: state, publish, path, lambda *a, **k: None)
    return policy, state, now, messages


def test_only_acknowledged_target_can_be_held(bridge_setup, monkeypatch):
    policy, state, now, messages = bridge_setup
    policy.enter()
    accepted = [.001]*7+[.038]
    policy.target(dict(target=accepted, image_time=now[0]))
    def no_receipt(*args, **kw):
        raise ValueError("no receipt")
    with monkeypatch.context() as ctx:
        ctx.setattr(policy, "publish", no_receipt)
        with pytest.raises(ValueError, match="no receipt"):
            policy.target(dict(target=[.002]*7+[.039], image_time=now[0]))
    policy.hold("S", keep_target=True)
    assert messages[-1] == ("mit", accepted)
    state.width = .064
    policy.enter()
    seed = messages[-1][1]
    state.width += .001
    policy.hold("S", keep_target=True)
    assert messages[-1] == ("mit", seed) and seed[7] == .064


@pytest.mark.parametrize("condition", ["expired", "watchdog", "tracking"])
def test_fault_does_not_resend_previous_js_target(bridge_setup, condition):
    policy, state, now, messages = bridge_setup
    policy.enter()
    policy.target(dict(target=[.001]*7+[.038], image_time=now[0]))
    if condition == "expired":
        now[0] += .36
        state.stamp = now[0]
    elif condition == "watchdog":
        state.ready, state.js_ready = True, False
    else:
        state.width += .01
    before = len(messages)
    with pytest.raises(ValueError):
        policy.hold("S", keep_target=True)
    assert len(messages) == before
    policy.hold()  # The command pipe's failure cleanup uses fresh measurements.
    assert messages[-1] == ("mit", [*state.q, state.width])


@pytest.mark.parametrize("speed", [3, 100])
def test_v112_js_stream_requires_fresh_mode_and_all_seven_targets(monkeypatch, speed):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"dual_arm_teleop/scripts"))
    import student_feedback as sf

    stream = sf.CommandStream(js_percent=speed)
    js_mode = bytes((1, 1, speed, 0xad, 0, 0, 0, 0))
    stream.observe(0x151, bytes((1, 1, 103-speed, 0xad, 0, 0, 0, 0)), 1.)
    for ident in sf.JS_TARGETS:
        stream.observe(ident, bytes(8), 1.)
    assert stream.mode(1.01) == "unconfirmed"
    stream.observe(0x151, js_mode, 1.01)
    assert stream.mode(1.02) == "js"
    assert stream.mode(1.06) == "unconfirmed"
    stream.observe(0x151, js_mode, 1.1)
    for ident in sf.JS_TARGETS[:-1]:
        stream.observe(ident, bytes(8), 1.1)
    assert stream.mode(1.11) == "unconfirmed"
    stream.observe(sf.JS_TARGETS[-1], bytes(8), 1.11)
    stream.observe(0x151, bytes.fromhex("010603ad00000000"), 1.12)
    assert stream.mode(1.12) == "unconfirmed"
    for ident in sf.MIT_TARGETS:
        stream.observe(ident, bytes(8), 1.13)
    assert stream.mode(1.14) == "mit"


@pytest.mark.parametrize(("pose_age", "can_age", "source"), [
    (.151, .012, "FoundationPose 方块位姿"),
    (.040, .151, "CAN 关节反馈"),
    (.151, .151, "FoundationPose 方块位姿和CAN 关节反馈"),
    (-.050, .010, "FoundationPose 方块位姿"),
])
def test_trial_reports_the_stale_clock(monkeypatch, pose_age, can_age, source):
    monkeypatch.setattr(student_trial, "time", SimpleNamespace(monotonic=lambda: 10.))
    state = SimpleNamespace(stamp=10.-can_age)
    with pytest.raises(ValueError, match=source+"时间戳超出范围"):
        student_trial.StudentTrial.check_age(state, 10.-pose_age)


def test_n_waits_for_new_observations_between_actions(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    predictions = []
    def predict(fb, cube):
        predictions.append((fb.stamp, cube.copy()))
        return np.zeros(5), np.r_[fb.q, fb.width], None
    trial.ctrl.predict = predict
    trial.start("step", state, pose, now[0])
    tick()
    assert trial.batch_completed == 1
    arrival = now[0]
    now[0] += .02
    state.stamp = now[0]
    trial.tick(state, pose, arrival)
    assert len(predictions) == 1
    state.stamp = arrival
    trial.tick(state, pose, now[0])
    assert len(predictions) == 1
    tick()
    assert trial.batch_completed == len(predictions) == 2
    trial.stop("S", keep_target=True)
    count = len(calls)
    tick()
    assert len(calls) == count
    trial.start("step", state, pose, now[0])
    assert trial.batch_completed == 0
    for _ in range(10):
        tick()
    assert trial.mode == "idle" and trial.steps == 12
    assert calls[-1][1]["keep_target"]


def test_n_and_g_continue_across_300_actions(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.ctrl.predict = lambda fb, _: (np.zeros(5), np.r_[fb.q, fb.width], None)
    trial.start("run", state, pose, now[0])
    for _ in range(301):
        tick()
    assert trial.mode == "run" and trial.steps == 301
    trial.stop("S", keep_target=True)
    trial.start("step", state, pose, now[0])
    for _ in range(10):
        tick()
    assert trial.mode == "idle" and trial.batch_completed == 10
    assert [f["action_id"] for op, f in calls if op == "target"] == list(range(1, 312))
    assert calls[-1][1]["keep_target"]


def test_n_batch_straddles_former_limit(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.steps = 298
    trial.ctrl.predict = lambda fb, _: (np.zeros(5), np.r_[fb.q, fb.width], None)
    trial.start("step", state, pose, now[0])
    for _ in range(10):
        tick()
    assert trial.mode == "idle" and trial.steps == 308
    assert calls[-1][0] == "hold" and calls[-1][1]["keep_target"]


@pytest.mark.parametrize("measured_deg", [0., -.18])
def test_n_does_not_count_a_stalled_or_reversed_small_move(trial_setup, measured_deg):
    trial, state, pose, now, calls, tick = trial_setup
    desired = np.r_[state.q, state.width]
    desired[2] = np.deg2rad(.24)
    trial.ctrl.predict = lambda *_: (np.zeros(5), desired, None)
    trial.start("step", state, pose, now[0])
    state.q[2] = np.deg2rad(measured_deg)
    with pytest.raises(ValueError, match=r"N 1/10 单步实测未到位.*J3.*允许 0\.192°"):
        for _ in range(65):
            tick()
    assert trial.batch_completed == 0


def test_n_accepts_recorded_settled_joint_errors(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    desired = np.r_[np.deg2rad([-.432, -.271, .309, -.035, .045, -.688, -.119]), .07525]
    trial.ctrl.predict = lambda *_: (np.zeros(5), desired, None)
    trial.start("step", state, pose, now[0])
    for _ in range(25):
        tick()
    assert trial.batch_completed == 0
    state.q = np.deg2rad([-.281, -.021, .018, 0., 0., -.618, .009]).tolist()
    state.width = .07531
    tick()
    assert trial.batch_completed == 1


def test_n_completes_ten_partially_tracked_moves_and_holds(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    def predict(fb, _):
        desired = np.r_[fb.q, fb.width]
        desired[2] += np.deg2rad(.68)
        return np.zeros(5), desired, None

    trial.ctrl.predict = predict
    trial.start("step", state, pose, now[0])
    for _ in range(400):
        tick()
        op, message = calls[-1]
        if op == "hold":
            break
        if op == "target":
            # Follow 30% of this substep's transmitted displacement.
            start = message["q_in"][2]
            state.q[2] = start + .30 * (message["target"][2] - start)
    assert trial.batch_completed == 10 and trial.mode == "idle"
    assert calls[-1][0] == "hold" and calls[-1][1]["keep_target"]


@pytest.mark.parametrize("mode", ["step", "run"])
def test_occlusion_uses_last_measurement_and_recovers(trial_setup, mode):
    trial, state, pose, now, calls, tick = trial_setup
    trial.ctrl.predict = lambda fb, _: (np.zeros(5), np.r_[fb.q, fb.width], None)
    trial.start(mode, state, pose, now[0])
    tick()
    measured_at = now[0]
    for _ in range(3):
        now[0] += .03
        state.stamp = now[0]
        trial.tick(state, None, now[0])
        op, fields = calls[-1]
        assert op == "target" and fields["pose_held"]
        assert fields["pose_time"] == fields["current_pose_time"] == measured_at
        assert fields["image_time"] == fields["feedback_time"] == now[0]
        np.testing.assert_array_equal(fields["current_pose"], pose)
    pose[0] += .003
    tick()
    assert not calls[-1][1]["pose_held"]
    assert calls[-1][1]["current_pose_time"] == now[0]
    np.testing.assert_array_equal(calls[-1][1]["current_pose"], pose)


def test_persistent_occlusion_runs_until_pause_and_can_resume(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("run", state, pose, now[0])
    seen_at = now[0]
    for _ in range(600):
        now[0] += .02
        state.stamp = now[0]
        trial.tick(state, None, now[0])
    assert trial.mode == "run" and trial.steps == 600
    targets = [f for op, f in calls if op == "target"]
    assert all(f["pose_held"] and f["current_pose_time"] == seen_at for f in targets)
    assert targets[-1]["image_time"] == now[0]
    trial.stop("S", keep_target=True)
    assert calls[-1][0] == "hold" and calls[-1][1]["keep_target"]
    before = len(calls)
    tick()
    assert len(calls) == before
    trial.ctrl.predict = lambda fb, _: (np.zeros(5), np.r_[fb.q, fb.width], None)
    trial.start("step", state, None, now[0])
    for _ in range(10):
        now[0] += .02
        state.stamp = now[0]
        trial.tick(state, None, now[0])
    assert trial.mode == "idle" and trial.batch_completed == 10
    assert calls[-2][1]["pose_time"] == seen_at


def test_occluded_pose_cannot_certify_lift_or_mask_stale_can(trial_setup):
    trial, state, pose, now, calls, tick = trial_setup
    trial.start("run", state, pose, now[0])
    state.stamp -= .2
    with pytest.raises(ValueError, match="CAN"):
        trial.tick(state, None, now[0])
    pose[2] += .201
    tick()
    assert trial.mode == "run"
    for _ in range(70):
        now[0] += .02
        state.stamp = now[0]
        trial.tick(state, None, now[0])
    assert trial.mode == "run" and trial.hold_stamp is None
    for _ in range(50):
        tick()
    assert trial.mode == "run"
    tick()
    tick()
    assert trial.mode == "done" and "Measured lift" in trial.status


@pytest.mark.parametrize("mode", ["step", "run"])
def test_policy_can_close_on_first_action(trial_setup, mode):
    trial, state, pose, now, calls, tick = trial_setup
    raw = np.array([-.7, .5, -.8, .3, -1.])
    desired = np.r_[state.q, state.width-.002]
    trial.ctrl.predict = lambda *_: (raw.copy(), desired, None)
    trial.start(mode, state, pose, now[0])
    tick()
    fields = calls[-1][1]
    np.testing.assert_array_equal(fields["action"], raw)
    np.testing.assert_array_equal(fields["policy_action"], raw)
    assert fields["target"][7] < state.width


def test_previous_checkpoint_keeps_20mm_mit_verification(trial_setup):
    base, state, pose, now, calls, _ = trial_setup
    base.ctrl.policy_holds = False
    trial = student_trial.StudentTrial(base.ctrl, None, base.rpc)
    trial.start("run", state, pose, now[0])
    pose[2] += .021
    for _ in range(55):
        now[0] += .02
        state.stamp = now[0]
        trial.tick(state, pose, now[0])
    assert trial.mode == "done" and ">=20 mm" in trial.status
    assert all(op != "target" for op, _ in calls)


@pytest.mark.parametrize("mode", ["step", "run"])
def test_timed_start_with_delayed_encoders_and_gripper(trial_setup, mode):
    trial, state, pose, now, calls, tick = trial_setup
    trial.timed = True
    trial.ctrl.profile = "open_first_followup"
    trial.ctrl.env.joint_speed = 3.
    def predict(fb, _, *, previous_opening):
        return np.zeros(5), np.r_[np.asarray(fb.q)-.055, previous_opening-.0032], None
    trial.ctrl.predict = predict
    for _ in range(2):  # Starting again after S must ramp from rest too.
        trial.start(mode, state, pose, now[0])
        start = np.array(state.q)
        # Simulate the two long first intervals seen on hardware without any
        # encoder progress. The first request still gets only one ramp tick.
        now[0] += .02
        before = len(calls)
        for i in range(8):
            tick()
            goal = np.asarray(calls[-1][1]["target"])
            previous = start if i == 0 else last[:7]
            if i == 0:
                assert np.deg2rad(.02) < max(abs(goal[:7]-previous)) < np.deg2rad(.2)
            assert max(abs(goal[:7]-start)) <= .004000001
            assert state.width-goal[7] <= .006000001
            last = goal
        assert len(calls) == before+8
        trial.stop("S", keep_target=True)
        assert calls[-1] == ("hold", {"reason": "S", "keep_target": True})


def test_timed_resume_seeds_encoders_preserves_loaded_opening(bridge_setup):
    policy, state, now, messages = bridge_setup
    def publish(target, stamp, fb, *, mode):
        messages.append((mode, list(target)))
        state.js_ready = mode == "timed_js"
        state.ready = not state.js_ready
    policy.publish = publish
    policy.enter("under2s_spatial_03")
    target = [.006]*7 + [.037]
    policy.target(dict(target=target, image_time=now[0]))
    policy.hold("S", keep_target=True)
    assert messages[-1] == ("timed_mit", target)
    state.q[2] = -.003
    seed = policy.enter("under2s_spatial_03")
    assert seed == [*state.q, target[7]] == messages[-1][1]
