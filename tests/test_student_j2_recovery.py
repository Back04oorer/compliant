"""Run in the deployment ROS environment. All feedback and publishers are simulated."""
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def modules(monkeypatch):
    pytest.importorskip("rclpy")
    pytest.importorskip("pyAgxArm")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "dual_arm_teleop/scripts"))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import student_right_bridge as bridge
    import student_start_pose as home
    return home, bridge


@pytest.mark.parametrize("case", ["normal", "max_entry", "settled_inside", "breakaway", "pause", "stall", "no_echo", "wrong_echo",
                                   "lost_echo", "reverse", "fault", "stale", "other_joint"])
def test_recovery_before_homing(modules, monkeypatch, case):
    home, bridge = modules
    np = home.np
    initial = np.deg2rad([3.7, -100.107, -3.85, 122.75, .46, 4.83, 73.84])
    if case == "max_entry":
        initial[1] = home.J2_LOW - home.J2_MAX_LEAD
    if case in ("breakaway", "no_echo", "wrong_echo", "lost_echo", "stall"):
        initial[1] = math.radians(-100.285)
    goal = np.deg2rad([-79.7, -28.9, 111.2, 102.8, 37.7, 21.2, 67.])
    sim = SimpleNamespace(q=initial.copy(), desired=initial.copy(), clock=0., normal_steps=0)
    recovery = []
    sweeps = []

    def sweep(a, b, *_):
        sweeps.append((a.copy(), b.copy()))
        return 2

    path = SimpleNamespace(goal=goal, sweep=sweep, check=lambda *_: None)
    monkeypatch.setattr(home, "StartPath", lambda: path)
    monkeypatch.setattr(home.time, "monotonic", lambda: sim.clock)
    monkeypatch.setattr(home.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(home, "stop_key", lambda: nullcontext(lambda: case == "pause" and len(recovery) >= 5))
    def read():
        sim.clock += .04
        speed = .12 if sim.normal_steps else math.radians(.4)
        delta = np.clip(sim.desired - sim.q, -speed*.04, speed*.04)
        if case == "settled_inside" and not sim.normal_steps:
            # Simulate residual error under load at the intermediate waypoint.
            delta[1] = min(delta[1], home.J2_LOW + math.radians(.3) - sim.q[1])
        if case == "breakaway" and sim.q[1] == initial[1] and sim.desired[1] - sim.q[1] < math.radians(.8):
            delta[1] = 0
        if case in ("stall", "wrong_echo", "lost_echo", "no_echo"):
            delta[:] = 0
        sim.q += delta
        inject = len(recovery) >= 5
        if inject and case == "other_joint":
            sim.q[3] = math.radians(124.)
        if inject and case == "reverse":
            sim.q[1] -= math.radians(.09)
        echo = sim.desired[1]
        if case == "wrong_echo":
            echo = home.J2_LOW
        if case == "no_echo" or (case == "lost_echo" and echo - sim.q[1] > math.radians(.8)):
            echo = None
        return SimpleNamespace(j2_mit_target=echo, j6_mit_target=sim.desired[5],
                               q=sim.q.copy(), qd=delta/.04, width=.0997,
                               stamp=sim.clock - int(inject and case == "stale"),
                               ready=not (inject and case == "fault"))

    def publish(target, stamp, state, *, recovery_origin=None, wrist_home=False):
        bridge.validate(target, stamp, state, recovery_origin=recovery_origin, wrist_home=wrist_home)
        if recovery_origin is None:
            if not sim.normal_steps:
                if case == "settled_inside":
                    assert state.q[1] == pytest.approx(home.J2_LOW + math.radians(.3))
                else:
                    assert abs(state.q[1]-home.J2_RECOVERED) <= math.radians(.15)
            sim.normal_steps += 1
        else:
            assert sim.normal_steps == 0
            assert target[1] >= home.J2_LOW and target[7] == .0997
            assert all(target[i] == initial[i] for i in (0, 2, 3, 4, 5, 6))
            previous = recovery[-1] if recovery else home.J2_LOW
            if case in ("lost_echo", "stall") and target[1] < previous:
                assert target[1] == home.J2_LOW
            else:
                assert 0 <= target[1]-previous <= math.radians(.4)*.04 + 1e-12
            assert target[1] - state.q[1] <= home.HOME_MAX_LEAD + 1e-12
            recovery.append(target[1])
        sim.desired = np.array(target[:7])

    def run():
        return home.prepare_start(read, lambda: publish, execute=True, confirmed=True)

    if case in ("normal", "max_entry", "settled_inside", "breakaway"):
        assert run() and sim.normal_steps and max(abs(sim.q-goal)) <= home.ARRIVAL
        assert sweeps[0][1][1] == home.J2_RECOVERED
        assert np.array_equal(sweeps[0][1], sweeps[1][0])
    else:
        if case == "pause":
            assert not run()
        elif case == "stall":
            with pytest.raises(ValueError, match="发送回显.*实测.*连续两秒未见有效回正"):
                run()
            assert recovery[-1] == home.J2_LOW
        elif case in ("wrong_echo", "no_echo", "lost_echo"):
            with pytest.raises(ValueError, match="未取得匹配的 CAN"):
                run()
            if case == "lost_echo":
                assert recovery[-1] == home.J2_LOW
            else:
                assert max(recovery) <= initial[1] + home.J2_MAX_LEAD
        else:
            with pytest.raises(ValueError):
                run()
        assert recovery and sim.normal_steps == 0


def test_in_range_start_vs_crossing_the_limit_during_confirmation(modules):
    home, _ = modules
    q = [0.] * 7
    state = SimpleNamespace(q=q)
    q[1] = math.radians(-99.920)
    assert home.recovery_waypoint(state) is None
    assert home.recovery_waypoint(state, was_outside=True)[1] == home.J2_RECOVERED
    q[1] = math.radians(-100.285)
    assert home.recovery_waypoint(state)[1] == home.J2_RECOVERED


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("blocked", [False, True])
def test_homing_with_lagging_wrist(modules, monkeypatch, sign, blocked):
    home, bridge = modules
    np = home.np
    # Relative direction and wrist lag reconstructed from the stopped follower.
    start = np.deg2rad([-8.907, -93.952, 5.541, 121.120, 4.710, 3.311, 75.111])
    direction = np.array([-.67, .61, 1., -.17, .31, sign*.169, -.077])
    goal = start + .25 * direction
    desired = start.copy()
    clock = 0.
    steps = []
    path = SimpleNamespace(goal=goal, sweep=lambda *_: None)
    monkeypatch.setattr(home.time, "monotonic", lambda: clock)

    def read():
        nonlocal clock
        clock += .04
        measured = (start if blocked else desired).copy()
        measured[5] -= sign * math.radians(1.109)
        return SimpleNamespace(q=measured, ready=True, width=.08, stamp=clock, qd=np.zeros(7))

    def send(target, stamp, state):
        bridge.validate(target, stamp, state)
        desired[:] = target[:7]
        assert max(abs(desired - state.q)) <= home.HOME_MAX_LEAD + 1e-12
        progress = desired[2] - start[2]
        assert np.allclose(desired, start + progress * direction)
        steps.append(progress)

    def run():
        return home.follow(path, start, .08, read, send, lambda: False)

    if blocked:
        with pytest.raises(ValueError, match="J6"):
            run()
        assert clock < 4.2
    else:
        assert run()
        assert 0 < steps[0] < home.SPEED*.04
        assert steps[-1] >= .25 - home.ARRIVAL


def test_exception_only_for_j2_entry_feedback(modules):
    home, bridge = modules
    q = [0.] * 7
    q[1] = home.J2_LOW - math.radians(.107)
    origin = SimpleNamespace(q=q, stamp=bridge.time.monotonic(), ready=True, qd=[0.]*7, width=.08)
    target = [*q, origin.width]
    target[1] = home.J2_LOW
    with pytest.raises(ValueError, match="J2"):
        bridge.validate(target, origin.stamp, origin)
    bridge.validate(target, origin.stamp, origin, recovery_origin=origin)
    for i, value in ((0, .001), (1, home.J2_LOW-.001), (1, home.J2_RECOVERED+.001), (7, .079)):
        invalid = target.copy()
        invalid[i] = value
        with pytest.raises(ValueError):
            bridge.validate(invalid, origin.stamp, origin, recovery_origin=origin)
    for i, value in ((1, home.J2_LOW-math.radians(.601)), (1, math.radians(100.2)), (3, math.radians(123.1))):
        invalid = q.copy()
        invalid[i] = value
        with pytest.raises(ValueError):
            home.check_limits(invalid, j2_entry=True)


@pytest.mark.parametrize("case", ["breakaway", "blocked", "lost_echo", "pause"])
def test_wrist_must_move_before_other_joints(modules, monkeypatch, case):
    home, bridge = modules
    np = home.np
    start = np.deg2rad([-13.013, -90.472, 11.278, 121.121, 5.693, 2.205, 75.710])
    goal = np.deg2rad([-79.7, -28.9, 111.2, 102.8, 37.7, 21.2, 67.])
    wrist = home.wrist_waypoint(start, goal)
    other = [0, 1, 2, 3, 4, 6]
    path = SimpleNamespace(goal=goal, sweep=lambda *_: None)
    q, desired = start.copy(), start.copy()
    clock = peak_gap = 0.
    released = unloaded = whole_arm = False
    monkeypatch.setattr(home.time, "monotonic", lambda: clock)

    def read():
        nonlocal clock, released
        clock += .04
        delta = np.clip(desired-q, -.12*.04, .12*.04)
        if case == "breakaway" and desired[5]-q[5] >= math.radians(2.4):
            released = True
        if not released:
            delta[5] = 0
        q[:] += delta
        echo = desired[5]
        if case == "lost_echo" and peak_gap > home.HOME_MAX_LEAD:
            echo = start[5]
        return SimpleNamespace(q=q.copy(), ready=True, width=.094277, stamp=clock,
                               qd=delta/.04, j6_mit_target=echo)

    def send(target, stamp, state, *, wrist_home=False):
        nonlocal peak_gap, unloaded, whole_arm
        bridge.validate(target, stamp, state, wrist_home=wrist_home)
        if wrist_home:
            if not np.allclose(np.array(target)[other], start[other]):
                whole_arm = True
                assert released and abs(q[5]-goal[5]) <= home.ARRIVAL
                assert target[5] == pytest.approx(goal[5])
            else:
                assert abs(target[5]-desired[5]) <= .04*home.WRIST_HOME_SPEED + 1e-12
        else:
            unloaded = True
            assert target[5] == q[5]
        peak_gap = max(peak_gap, abs(target[5]-state.q[5]))
        desired[:] = target[:7]

    def run():
        return home.align_wrist_and_follow(path, start, wrist, .094277, read, send,
                                           lambda: case == "pause" and peak_gap > .025, lambda _: None)

    if case == "breakaway":
        assert run() and whole_arm and max(abs(q-goal)) <= home.ARRIVAL
    else:
        if case == "pause":
            assert not run()
        else:
            with pytest.raises(ValueError, match="J6"):
                run()
        assert unloaded and not whole_arm and np.array_equal(q[other], start[other])
        assert clock < 4.2
    assert home.HOME_MAX_LEAD < peak_gap <= home.WRIST_HOME_LEAD + 1e-12
