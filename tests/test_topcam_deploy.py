"""Offline contracts for the distilled TopCam route. Never enable hardware."""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_wide_rotated_mask_needs_depth_and_unique_candidate(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(ROOT/".foundationpose/tools"))
    from black_cube import BlackCubeSearch
    from workspace_overlay import TrainingWorkspace

    k = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = .62
    area = TrainingWorkspace(transform, np.array([0., 0., .02]), np.full(2, .3),
                             SimpleNamespace(fx=600., fy=600., ppx=320., ppy=240.))
    search = BlackCubeSearch(area, k)
    image = np.full((480, 640, 3), 220, np.uint8)
    depth = np.full(image.shape[:2], .62, np.float32)
    diamond = np.array([[0, -29], [29, 0], [0, 29], [-29, 0]])
    cv2.fillConvexPoly(image, diamond + [461, 100], (0, 0, 0))
    assert search.candidate(image, depth) is None
    depth[image[:, :, 0] == 0] = .58
    assert search.candidate(image, depth)[100, 461]
    cv2.fillConvexPoly(image, diamond + [320, 240], (0, 0, 0))
    depth[image[:, :, 0] == 0] = .58
    assert search.candidate(image, depth) is None


def test_topcam_closing_lead_preserves_arm_slew_and_contact():
    from sim.piper_fast_grasp.student_trial import mit_waypoint, jaw_gap_limit
    arm = np.linspace(-.3, .3, 7)
    def waypoint(measured, previous, desired, fast=True):
        target = mit_waypoint(np.r_[arm, desired], np.r_[arm+.01, previous],
                              SimpleNamespace(width=measured), .01, fast_close=fast)
        np.testing.assert_array_equal(target[:7], arm)
        assert abs(target[7]-previous) <= .001600001
        assert abs(target[7]-measured) <= jaw_gap_limit(target[7], measured, fast_close=fast)
        return target[7]

    assert waypoint(.056, .050, .023) == pytest.approx(.0484)
    assert waypoint(.056, .050, .023, False) == pytest.approx(.050)
    assert waypoint(.056, .040, .023) == pytest.approx(.040)
    assert waypoint(.045, .035, .023) == pytest.approx(.034)
    for args in [(.040, .034, .023), (.039, .034, .023), (.050, .056, .09)]:
        assert waypoint(*args) == waypoint(*args, False)


@pytest.mark.parametrize("policy,enabled", [("student", True), ("wide", True), ("centered", True),
                                            ("04", False), ("06", False), ("", False)])
def test_fast_close_bridge_is_directional_and_student_only(monkeypatch, policy, enabled):
    pytest.importorskip("rclpy")
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    monkeypatch.syspath_prepend(str(ROOT/"dual_arm_teleop/scripts"))
    import time
    from student_feedback import Feedback
    from student_policy_bridge import PolicyJS
    from student_right_bridge import validate
    monkeypatch.setenv("BRIAN_STUDENT_TOPCAM", policy)
    session = PolicyJS(lambda: Feedback([0.]*7, [0.]*7, .076, 0., True, time.monotonic()), Mock(), None, Mock())
    session.enter("mit_sysid_121443_v5", control_hz=100)
    for measured, command, ok in [(.056, .040, enabled), (.050, .034, enabled),
                                  (.060, .041, False), (.045, .033, False),
                                  (.055, .070, False), (.040, .034, True)]:
        state = session.read()
        state.width = measured
        target = [*state.q, command]
        for check in (lambda: session.check_target(state, target),
                      lambda: validate(target, state.stamp, state, change_mode=True, timed=True, direct_mit=True)):
            if ok:
                check()
            else:
                with pytest.raises(ValueError, match="夹爪"):
                    check()
    with pytest.raises(ValueError, match="1.6 mm"):
        session.target(dict(target=[0.]*7+[.070], image_time=time.monotonic()))


@pytest.fixture
def timeline(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'dual_arm_teleop/scripts'))
    from student_feedback import JointTimeline
    return JointTimeline()


def test_per_packet_alignment_and_units(timeline):
    for index, key in enumerate(timeline.samples):
        size = 1 if key in (0x2A9, 0x2A8) else 2
        offset = index*.0005
        for delta in (-.005, .005):
            stamp = 12+offset+delta
            units = (40000 if key == 0x2A8 else 90000)+round(1e6*(offset+delta))
            timeline.append(key, stamp, (units,)*size)
    q, width = timeline.at(12, timeout=0)
    np.testing.assert_allclose(q, [math.pi/2]*7)
    assert width == pytest.approx(.04)
    with pytest.raises(ValueError):
        timeline.at(12.01, timeout=0)
    with pytest.raises(ValueError):
        timeline.at(11.98, timeout=0)


def test_no_extrapolation_across_dropout(timeline):
    for key in timeline.samples:
        for stamp in (1., 1.2, 1.1):
            timeline.append(key, stamp, (1,))
    with pytest.raises(ValueError, match='中断'):
        timeline.at(1.15, timeout=0)


def test_motion_prior_residual_and_private_fk(timeline):
    torch = pytest.importorskip('torch')
    pytest.importorskip('mujoco')
    pytest.importorskip('gymnasium')
    from sim.piper_fast_grasp.env import VerticalLift20Env
    from sim.piper_fast_grasp.model import D435_20261214
    from sim.piper_fast_grasp.mit_tracking import CameraFeedback, check_tracking, predict_seed
    env = VerticalLift20Env(scene=D435_20261214)
    env.reset(seed=3)
    original = env.reference.qpos.copy()
    fk = CameraFeedback(env, SimpleNamespace(at=lambda _: (env.start_joints, .04)))
    tip, width = fk.at(10.)
    np.testing.assert_allclose(tip, [-.337, -.127, .138], atol=1e-5)
    np.testing.assert_array_equal(env.reference.qpos, original)
    previous = torch.eye(4)[None]
    rise = np.array([0., 0., .042])
    guess, delta = predict_seed(previous, np.eye(3), tip, tip+rise, width)
    np.testing.assert_allclose(guess[0, :3, 3], rise)
    check_tracking(tip+rise, tip, delta)
    with pytest.raises(ValueError):
        check_tracking(tip+rise, tip)
    with pytest.raises(ValueError):
        check_tracking(tip+2*rise, tip, delta)
    for opening in (.03499, .04501):
        same, delta = predict_seed(previous, np.eye(3), tip, tip+rise, opening)
        assert same is previous and delta is None
    assert predict_seed(previous, np.eye(3), None, tip, width)[1] is None


@pytest.mark.parametrize("policy", ["student", "wide", "centered"])
def test_check_only_never_selects_mux_or_probes(monkeypatch, policy):
    pytest.importorskip('rclpy')
    monkeypatch.syspath_prepend(str(ROOT/'dual_arm_teleop/scripts'))
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    import student_deploy as deploy
    monkeypatch.setattr(deploy, 'bound_interface', lambda: 'offline')
    for name in ('preflight', 'prepare_start', 'check_mit_follower', 'mux_identity'):
        monkeypatch.setattr(deploy, name, Mock())
    for name in ('connect_sender', 'probe_follower', 'preview_process'):
        monkeypatch.setattr(deploy, name, Mock(side_effect=AssertionError('unexpected publisher')))
    node = Mock()
    deploy.check_topcam(node, policy=policy)
    node.create_client.assert_not_called()
    deploy.check_mit_follower.assert_called_once_with(node, topcam=True)
    options = {} if policy == 'student' else {policy: True}
    assert deploy.prepare_start.call_args.kwargs == dict(execute=False, scene_path=deploy.TOPCAM_SCENE, **options)
    assert deploy.prepare_start.call_args.args[1] is None


def test_follower_requires_direct_mit_and_identified_parameters(monkeypatch):
    pytest.importorskip('rclpy')
    monkeypatch.syspath_prepend(str(ROOT/'dual_arm_teleop/scripts'))
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    import student_deploy as deploy
    from rclpy.parameter import Parameter
    from piper_nero_teleop.student_receipt import DIRECT_MIT_PREFIX
    node, pending = Mock(), Mock()
    client = node.create_client.return_value
    client.call_async.return_value = pending
    monkeypatch.setattr(deploy.rclpy, 'spin_until_future_complete', lambda *a, **kw: None)
    values = ['mit_gravity', True, 200., 0., .1, 1., [8., 8., 8., 8., 6., 5., 3.],
              [.8, .8, .8, .7, .5, .4, .3], [1.]*7, [18., 18., 18., 14., 8., 8., 8.], 1.5]
    def verify(params, *, prefix=None, scale=None):
        gravity = [1., .96, .97, .95, 1., 1., 1.] if scale is None else scale
        direct = [DIRECT_MIT_PREFIX] if prefix is None else prefix
        pending.result.side_effect = [SimpleNamespace(values=[Parameter('x', value=v).get_parameter_value()
                                                             for v in group])
                                      for group in (params, [gravity], direct)]
        deploy.check_mit_follower(node, topcam=True)
    verify(values)
    with pytest.raises(ValueError, match='student_direct_mit_prefix'):
        verify(values, prefix=[])
    with pytest.raises(ValueError, match='gravity_joint_scale'):
        verify(values, scale=[1.]*7)
    with pytest.raises(ValueError, match='gripper_follow_force_default'):
        verify(values[:-1]+[3.])
    values[6][0] = 231.3
    with pytest.raises(ValueError, match='follower_mit_kp'):
        verify(values)


@pytest.mark.parametrize("scenario", ["premature", "running", "stopped", "repeat"])
def test_topcam_return_protocol(monkeypatch, scenario):
    pytest.importorskip("rclpy")
    from contextlib import nullcontext
    import io
    import json
    import time
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    monkeypatch.syspath_prepend(str(ROOT/"dual_arm_teleop/scripts"))
    import student_policy_bridge as bridge
    from student_feedback import Feedback

    monkeypatch.setenv("BRIAN_STUDENT_TOPCAM", "student")
    monkeypatch.setattr(bridge, "trial_log", lambda root: nullcontext(Mock()))
    monkeypatch.setattr(bridge.select, "select", lambda *args: ([True], [], []))
    start = dict(op="start", profile="mit_sysid_121443_v5", control_hz=100)
    commands = [] if scenario == "premature" else [start]
    if scenario in ("stopped", "repeat"):
        commands.append(dict(op="hold", reason="done", keep_target=True))
    commands.append(dict(op="return_home"))
    if scenario == "repeat":
        commands.extend([dict(op="continue"), start])
    if scenario == "stopped":
        commands.extend([dict(op="stop"), start])
    source = io.StringIO("".join(json.dumps(req)+"\n" for req in commands))
    output = io.StringIO()
    width = .040
    def read():
        return Feedback([0.]*7, [0.]*7, width, 0., True, time.monotonic())
    def return_home(stopped):
        nonlocal width
        if stopped():
            return False
        width = .076
        return True
    home = Mock(side_effect=return_home)
    args = (read, Mock(), source, output)
    if scenario != "repeat":
        with pytest.raises(ValueError, match="回位"):
            bridge.policy_pipe(*args, return_home=home)
        assert home.call_count == int(scenario == "stopped")
    else:
        bridge.policy_pipe(*args, return_home=home)
        assert home.call_count == 1
        # The next session seeds from the restored width, never the previous hold.
        assert json.loads(output.getvalue().splitlines()[-1])["result"][7] == .076
