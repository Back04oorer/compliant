"""Legion J homing regression. No ROS nodes, sockets, publishers or live feedback."""
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def app(monkeypatch):
    pytest.importorskip("rclpy")
    root = Path(__file__).resolve().parents[1] / "outputs/topcam_fp_timing_10_warm_100hz"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "dual_arm_teleop/scripts"))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    names = ("student_deploy", "student_right_bridge", "student_js_home",
             "student_start_pose", "student_joint_limits")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        import student_deploy as deploy
        import student_joint_limits as limits
        import student_js_home as home
        import student_right_bridge as bridge
        for name in names:
            assert Path(sys.modules[name].__file__).resolve().parent == root / "scripts"
        yield SimpleNamespace(deploy=deploy, limits=limits, home=home, bridge=bridge)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def sample():
    return SimpleNamespace(q=list(map(math.radians, [4.820, -100.299, 2.628, 123.371, -1.369, 4.179, 89.387])),
                           qd=[0.] * 7, stamp=time.monotonic(), ready=True, js_ready=False, width=.073253)


def test_read_only_measured_pose(app, monkeypatch, capsys):
    d, b = app.deploy, app.bridge
    monkeypatch.setattr(d, "bound_interface", lambda: "mock")
    monkeypatch.setattr(b, "require_follower", lambda _: None)
    for module in (d, b):
        monkeypatch.setattr(module, "snapshot", lambda _: sample())
    monkeypatch.setattr(d, "check_mit_follower", lambda *args, **kwargs: None)
    monkeypatch.setattr(d, "mux_identity", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="J4"):
        b.preflight("mock", restore_gripper=True)
    d.check_topcam(None, policy="centered")
    text = capsys.readouterr().out
    assert "123.371°" in text and "随 M 向内回位" in text and "只读回位检查通过" in text


@pytest.mark.parametrize("q,width", [
    ([.07209955, 1.01089470, .04633849, .89411472, -.30056315, -.59538417, 1.12736052], .047278),
    ([.15943583, .75879935, -.03356268, 1.36709895, .23624777, .30499629, .97090921], .066099),
], ids=["180317", "180913"])
def test_j_return_inside_placement_area(app, monkeypatch, q, width):
    """Last logged joint positions before R, with simulated stationary start and tracking."""
    from student_start_pose import TOPCAM_SCENE, training_goal
    h = app.home
    opts = dict(scene_path=TOPCAM_SCENE, **h.home_workspace("centered"))
    clock = 0.
    sent = []
    monkeypatch.setattr(h.time, "monotonic", lambda: clock)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("unexpected prompt"))

    def read():
        nonlocal clock
        clock += .035
        mode, cmd = sent[-1] if sent else ("mit", [*q, width])
        return SimpleNamespace(q=cmd[:7], width=cmd[7], qd=[0.]*7, stamp=clock,
                               ready=mode == "mit", js_ready=mode == "js")

    def send(cmd, stamp, state, *, mode):
        app.bridge.validate(cmd, stamp, state, change_mode=True)
        sent.append((mode, cmd))

    with pytest.raises(h.CubeZoneClearanceError):
        h.prepare_start(read, None, execute=False, **opts)
    assert h.prepare_start(read, lambda: send, execute=True, return_stop=lambda: False, **opts)
    first_move = next(i for i, (_, cmd) in enumerate(sent) if cmd[:7] != q)
    assert sent[first_move-1][1][7] == pytest.approx(h.MAX_WIDTH)
    assert sent[-1][0] == "mit"
    assert sent[-1][1] == pytest.approx([*training_goal(TOPCAM_SCENE), h.TRAINING_WIDTH])


def test_j_return_still_checks_physical_collisions(app, monkeypatch):
    from student_start_pose import TOPCAM_SCENE
    h = app.home
    state = sample()
    state.q = [0.]*7

    def collision(path, *args, **kwargs):
        assert "桌面" in path.names and "方块摆放区" not in path.names
        assert any(j < len(path.geometry.geometryObjects) for i, j, _ in path.pairs)
        raise ValueError("桌面")

    monkeypatch.setattr(h.StartPath, "check", collision)
    with pytest.raises(ValueError, match="桌面"):
        h.prepare_start(lambda: state, lambda: pytest.fail("unexpected connection"), execute=True,
                        scene_path=TOPCAM_SCENE, centered=True, return_stop=lambda: False)


@pytest.mark.parametrize("case", ["max", "above", "below", "other", "j2", "invalid", "moving", "old", "js"])
def test_m_bounds(app, case):
    s, lim = sample(), app.limits
    if case == "max":
        s.q[3] = lim.J4_HIGH + lim.J4_ENTRY_MAX
        seed = lim.m_entry_seed(s)
        lim.check_limits(seed)
        assert s.q[3] - seed[3] == pytest.approx(math.radians(.60))
        return
    if case == "above":
        s.q[3] = lim.J4_HIGH + math.radians(.401)
    if case == "below":
        s.q[3] = math.radians(-58.1)
    if case == "other":
        s.q[4] = 9.
    if case == "j2":
        s.q[1] = lim.J2_LOW - lim.J2_MAX_LEAD - 1e-6
    if case == "invalid":
        s.q[3] = float("nan")
    if case == "moving":
        s.qd[3] = .101
    if case == "old":
        s.stamp -= .16
    if case == "js":
        s.ready, s.js_ready = False, True
    with pytest.raises(ValueError):
        lim.m_entry_seed(s)


def test_bridge_allows_only_exact_first_setpoint(app):
    s, lim = sample(), app.limits
    cmd = [*lim.m_entry_seed(s), s.width]
    assert cmd[1] == lim.J2_LOW and cmd[3] == lim.J4_ENTRY_TARGET
    for i in (0, 2, 4, 5, 6):
        assert cmd[i] == s.q[i]
    validate = app.bridge.validate
    validate(cmd, s.stamp, s, change_mode=True, m_entry=True)
    for kw in ({}, dict(change_mode=True), dict(change_mode=True, timed=True),
               dict(m_entry=True), dict(change_mode=True, timed=True, m_entry=True),
               dict(change_mode=True, direct_mit=True, timed=True, m_entry=True)):
        with pytest.raises(ValueError):
            validate(cmd, s.stamp, s, **kw)
    for i in range(8):
        wrong = cmd.copy()
        wrong[i] += .0001
        with pytest.raises(ValueError):
            validate(wrong, s.stamp, s, change_mode=True, m_entry=True)


@pytest.fixture
def fake_route(app, monkeypatch):
    from builtin_interfaces.msg import Time

    b = app.bridge
    node, receipt = Mock(), Mock()
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    node.get_name.return_value = "test_homing"
    def endpoints(name, ns=b.NS):
        return [SimpleNamespace(node_namespace=ns, node_name=name)]
    mux = endpoints("joint_cmd_mux_node")
    node.get_publishers_info_by_topic.side_effect = {
        b.CMD: endpoints("test_homing", "/"), b.MUX + "/output": mux, b.MUX + "/selected": mux,
        b.GRAVITY_TOPIC: endpoints("nero_gravity_node") }.__getitem__
    node.get_subscriptions_info_by_topic.side_effect = {
        b.CMD: mux, b.MUX + "/output": endpoints("nero_ctrl_node")}.__getitem__
    node.create_subscription.side_effect = lambda cls, topic, cb, qos: cb(SimpleNamespace(data=b.CMD))
    monkeypatch.delenv("BRIAN_STUDENT_MUX_ID", raising=False)
    monkeypatch.setattr(b, "require_follower", lambda _: None)
    monkeypatch.setattr(b, "GravityFeedback", lambda _: Mock(stamp=1.))
    monkeypatch.setattr(b, "FollowerReceipt", lambda *_: receipt)
    return node, receipt


def test_visual_dispatch_age(app, fake_route, monkeypatch):
    node, receipt = fake_route
    b = app.bridge
    monkeypatch.setattr(b.time, "monotonic", lambda: 10.)
    send = b.connect_sender(node, "mock", policy=True, timed_policy=True)
    receipt.send.reset_mock()  # exclude the startup probe
    state = sample()
    state.q = [0.]*7
    cmd = [*state.q, state.width]
    for age in (.1505, .180, .200):
        send(cmd, 10.-age, state, mode="direct_mit")
    with pytest.raises(ValueError, match="200 ms"):
        send(cmd, 9.799, state, mode="direct_mit")
    assert send(cmd, 9.799, state, mode="direct_mit", running_target=True) is False
    state.stamp = 9.849
    with pytest.raises(ValueError, match="CAN"):
        send(cmd, 9.82, state, mode="direct_mit")
    assert receipt.send.call_count == 3


def test_m_first_receipt_only(app, fake_route):
    node, receipt = fake_route
    b = app.bridge
    sender = b.connect_sender(node, "mock", confirm_first=True, homing=True)
    policy = b.connect_sender(node, "mock", policy=True)
    state = sample()
    cmd = [*app.limits.m_entry_seed(state), state.width]
    def attempt(send, mode):
        send(cmd, state.stamp, state, mode=mode, m_entry=True)
    with pytest.raises(ValueError, match="J4"):
        attempt(policy, "js")
    with pytest.raises(ValueError, match="J4"):
        attempt(sender, "mit")
    receipt.send.assert_not_called()
    attempt(sender, "js")
    with pytest.raises(ValueError, match="J4"):
        attempt(sender, "js")
    receipt.send.assert_called_once()
    assert list(receipt.send.call_args.args[1].position) == cmd
    node.create_publisher.return_value.publish.assert_not_called()
    state.ready, state.js_ready = False, True
    next_cmd = cmd.copy()
    next_cmd[3] -= .001
    sender(next_cmd, state.stamp, state, mode="js")
    node.create_publisher.return_value.publish.assert_called_once()
    with pytest.raises(ValueError, match="J4"):
        sender(cmd, state.stamp, state, mode="js")
    with pytest.raises(ValueError, match="J4"):
        policy(next_cmd, state.stamp, state, mode="js")
    state.q[3] = next_cmd[3]
    sender(next_cmd, state.stamp, state, mode="js")
    state.q[3] = b.J4_HIGH + .00005
    with pytest.raises(ValueError, match="J4"):
        sender(next_cmd, state.stamp, state, mode="js")


@pytest.mark.parametrize("case", ["reach", "cancel", "return", "other_mode", "unexpected", "stuck",
                                  "outward", "rebound", "stale", "lost", "later", "stop",
                                  "delayed", "edge", "cross", "miss_goal"])
def test_m_feedback_gate(app, case, monkeypatch):
    h, limits = app.home, app.limits
    clock = 0.
    monkeypatch.setattr(h.time, "monotonic", lambda: clock)
    def initial():
        s = sample()
        if case == "delayed":
            s.q[3] = math.radians(123.363)
        if case in ("edge", "cross"):
            s.q[3] = math.radians(123.004)
        return s
    start = initial()
    goal = h.np.array(limits.m_entry_seed(start))
    goal[1] += .05
    goal[3] -= .05
    checked, sent, reports = [], [], []
    def sweep(a, b, *args, **kwargs):
        checked.append((a.copy(), b.copy()))
        return 2
    monkeypatch.setattr(h, "StartPath", lambda **kw: SimpleNamespace(goal=goal, sweep=sweep))
    monkeypatch.setattr(h.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "" if case == "cancel" else "M")
    monkeypatch.setattr(h, "stop_key", lambda: nullcontext(lambda: case == "stop" and bool(sent)))
    reads = 0

    def read():
        nonlocal clock, reads
        clock += .035
        reads += 1
        s = initial()
        if case == "unexpected" and reads == 1:
            s.q[3] = limits.J4_HIGH - .01
        if case == "cross" and reads in (1, 2):
            s.q[3] = math.radians(122.999)
        if not sent:
            return s
        mode, cmd = sent[-1]
        s.ready, s.js_ready = mode == "mit", mode == "js"
        s.reported_motion = 1 if reads == 4 else 6
        if reads == 4 or case == "stop":
            if case == "outward":
                s.q[3] += .0006
            if case == "stale":
                s.stamp -= .2
            if case == "lost":
                s.ready = s.js_ready = False
            return s
        if (case == "rebound" and reads == 6) or (case == "later" and len(sent) > 2):
            return s
        s.q, s.width = cmd[:7], cmd[7]
        if case == "stuck" or (case in ("delayed", "edge", "cross") and reads <= 18):
            s.q[3] = start.q[3]
        if case == "miss_goal" and mode == "mit":
            s.q[0] += .03
        return s

    def send(cmd, stamp, state, *, mode, m_entry=False):
        previous = sent[-1][1][3] if sent and mode == "js" else None
        app.bridge.validate(cmd, stamp, state, change_mode=True, m_entry=m_entry, previous_j4=previous)
        limits.check_limits(cmd[:7])
        if not sent:
            assert mode == "js" and m_entry and cmd[7] == start.width
            assert cmd[:7] == limits.m_entry_seed(start)
            assert list(checked[-1][0]) == state.q and list(checked[-1][1]) == cmd[:7]
            if case == "cross":
                assert checked[0][0][3] < limits.J4_HIGH < state.q[3]
        else:
            assert not m_entry
            if mode == "js":
                assert reads >= 6
                if state.q[3] > limits.J4_HIGH:
                    assert cmd[3] <= previous and cmd[3] >= state.q[3] - limits.HOME_MAX_LEAD - 1e-12
        sent.append((mode, cmd))

    def run():
        return h.prepare_start(read, lambda: send, execute=True, centered=case != "other_mode",
                               return_stop=(lambda: False) if case == "return" else None, report=reports.append)

    if case in ("reach", "delayed", "edge", "cross"):
        assert run() and sent[-1][0] == "mit"
        if case != "reach":
            assert sent[8][1][3] < sent[0][1][3]
        assert "七轴实测到位" in reports[-1]
    elif case == "miss_goal":
        with pytest.raises(ValueError, match="未稳定在训练起姿"):
            run()
    elif case == "stuck":
        with pytest.raises(ValueError, match="停滞"):
            run()
        assert all(mode == "js" for mode, _ in sent)
    elif case == "cancel":
        assert run() is False and not sent
    else:
        with pytest.raises(ValueError, match="J4|反馈"):
            run()
        if case in ("return", "other_mode", "unexpected"):
            assert not sent
        elif case == "later":
            assert len(sent) == 3
        else:
            assert len([mode for mode, _ in sent if mode == "js"]) == 1


@pytest.mark.parametrize("case", ["cancel_m", "cancel_run", "bad_home", "bad_mit", "start"])
def test_preload_gate(app, monkeypatch, case):
    """No ROS calls, camera, or arm. The preview pipe receives only an authorized RUN."""
    d = app.deploy
    node = Mock()
    node.count_publishers.return_value = node.count_subscribers.return_value = 1
    node.create_subscription.side_effect = lambda typ, topic, cb, qos: cb(SimpleNamespace(data=d.CMD))
    child = Mock(returncode=0)
    child.poll.side_effect = lambda: 0 if child.stdin.write.called else None
    events = []

    def start(env, *, preload):
        assert preload and env["BRIAN_STUDENT_MUX_ID"] == "mock"
        events.append("preload")
        return nullcontext(child)

    def home(*args, **kwargs):
        events.append("home")
        return case != "cancel_m"

    def mit(*args, **kwargs):
        events.append("mit")
        if case == "bad_mit" and events.count("mit") == 2:
            raise ValueError("mit failed")

    monkeypatch.setenv("DISPLAY", "mock")
    monkeypatch.delenv("BRIAN_TUI_FOLLOWER_PID", raising=False)
    monkeypatch.setattr(d, "sys", SimpleNamespace(stdin=Mock()))
    d.sys.stdin.readline.return_value = "RUN" if case != "cancel_run" else ""
    monkeypatch.setattr(d, "select", SimpleNamespace(select=lambda *a: ([1], [], [])))
    monkeypatch.setattr(d, "termios", Mock())
    monkeypatch.setattr(d, "rclpy", Mock())
    for key in ("bound_interface", "require_follower", "preflight", "training_goal",
                "probe_follower", "snapshot", "check_home"):
        monkeypatch.setattr(d, key, Mock())
    monkeypatch.setattr(d, "mux_identity", lambda *a, **kw: "mock")
    monkeypatch.setattr(d, "check_mit_follower", mit)
    monkeypatch.setattr(d, "prepare_start", home)
    monkeypatch.setattr(d, "preview_process", start)
    if case == "bad_home":
        d.check_home.side_effect = [None, ValueError("home failed")]
    with (pytest.raises(ValueError, match="failed") if case.startswith("bad") else nullcontext()):
        d.deploy(node, topcam="centered")
    assert events[:3] == ["mit", "preload", "home"]
    if case == "start":
        assert events[-1] == "mit"
        child.stdin.write.assert_called_once_with(b"RUN\n")
        child.stdin.close.assert_called_once()
    else:
        child.stdin.write.assert_not_called()
