"""Offline contracts for the MIT candidate. No hardware or recorded data required."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sim.piper_fast_grasp import student_trial


@pytest.fixture
def runtime():
    pytest.importorskip('mujoco')
    pytest.importorskip('torch')
    pytest.importorskip('gymnasium')
    from sim.piper_fast_grasp import mit_student
    return mit_student


def test_gravity_only_and_exact_position_hold(runtime, tmp_path, monkeypatch):
    pytest.importorskip('scipy')
    from sim.piper_fast_grasp.train_mit_student import Plant
    gripper = tmp_path/'cal.json'
    gripper.write_text('{"simulated_amplitude": 10.0}')
    monkeypatch.setattr(Plant, 'gripper_config', gripper)
    e = Plant()
    e.apply_arm_fit(dict(kp=[150]*7, kv=[16]*7, armature=[.15]*7, frictionloss=[.1]*7, delay_ms=0.))
    e.reset(seed=53)
    assert e.model.body_gravcomp[e.box_body] == 0.
    assert e.model.opt.gravity[2] < -9.
    assert np.max(abs(e.data.qfrc_gravcomp[e.dofs])) > 1.
    np.testing.assert_allclose(e.data.qfrc_bias[e.dofs], e.data.qfrc_gravcomp[e.dofs], atol=1e-6)
    before = e.q.copy()
    e.target[:7] += .012
    e.step(np.zeros(5))
    np.testing.assert_array_equal(e.data.ctrl[e.arm], e.target[:7])
    assert np.max(abs(e.q-before)) > 1e-5


def test_actor_can_close_and_descend_together_then_lift_immediately(runtime):
    import torch
    commands = iter([[0., 0., -.038, 0., -.32], [0., 0., .035, .1, -.3]])
    ctrl = runtime.MitStudent(lambda _: torch.tensor(next(commands)))
    env = ctrl.env
    state = SimpleNamespace(q=env.start_joints, width=.076)
    pose = np.r_[env.layout_center, .02, 1., 0., 0., 0.]
    # The start is high and laterally offset, the jaw is partially open.
    action, target, tips = ctrl.predict(state, pose)
    assert target[7] == pytest.approx(.034)
    assert action[2] == pytest.approx(-.038)
    assert tips[0, 2]-tips[1, 2] > .025
    ctrl.accept()
    state.width = .073
    action, target, tips = ctrl.predict(state, pose)
    assert target[7] == pytest.approx(.035)
    assert action[2] == pytest.approx(.035)
    assert tips[1, 2]-tips[0, 2] > .025


def test_lift_feedback_preserves_descent_and_uses_measured_tip_velocity(runtime):
    xy = np.array([-.32, .04])
    original = np.array([.01, .02, -.03, .04, -.5])
    action = original.copy()
    low = runtime.Progress(xy, 0., np.r_[xy, .022], .020)
    assert runtime.lift_feedback(action, low, low, .002, .01) == 1.
    np.testing.assert_array_equal(action, original)
    high = runtime.Progress(xy, 0., np.r_[xy, .22], .020)
    prev = runtime.Progress(xy, 0., np.r_[xy, .218], .020)
    assert runtime.lift_feedback(action, high, prev, .002, .01) == pytest.approx(.1)
    np.testing.assert_allclose(action[:3], [-.038*.9, 0., .9*(.254-.08*.04-.22)-.022*.2], atol=1e-12)
    np.testing.assert_array_equal(action[3:], original[3:])


def test_mit_kinematics_matches_full_forward(runtime):
    mj = runtime.mujoco
    env = runtime.MitStudent(None).env
    model, ref = env.model, env.reference
    full = mj.MjData(model)

    def jacobian(data):
        jac = np.zeros((6, model.nv))
        mj.mj_jacSite(model, data, jac[:3], jac[3:], env.tip)
        return jac

    for q in (env.start_joints, env.start_joints+np.linspace(-.1, .1, 7)):
        ref.qpos[env.qa] = q
        full.qpos[:] = ref.qpos
        mj.mj_forward(model, full)
        runtime.tip_kinematics(env)
        np.testing.assert_array_equal(ref.site_xpos[env.tip], full.site_xpos[env.tip])
        np.testing.assert_array_equal(ref.site_xmat[env.tip], full.site_xmat[env.tip])
        np.testing.assert_array_equal(jacobian(ref), jacobian(full))


def test_only_js_uses_predicted_table_contacts(runtime):
    from sim.piper_fast_grasp.student_guard import StudentGuard
    contact = SimpleNamespace(geom1=1, geom2=3)
    env = SimpleNamespace(reference=SimpleNamespace(contact=[contact]), table=1, box=2,
                          limits=(-np.ones(7), np.ones(7)), control_hz=100)
    ctrl = runtime.MitStudent(None, env)
    state = SimpleNamespace(q=np.zeros(7), qd=np.zeros(7))
    args = (state, np.zeros(7), np.zeros(8), np.zeros((2, 3)), None, np.zeros(7))
    ctrl.check(*args)
    js = StudentGuard()
    js.env, js.policy_holds, js.timed = env, True, False
    with pytest.raises(ValueError, match='接触桌面'):
        js.check(*args)
    state.qd[0] = np.nan
    with pytest.raises(ValueError, match='速度反馈无效'):
        ctrl.check(*args)


def test_topcam_descent_replay_keeps_other_bounds_and_legacy_checks(runtime):
    from sim.piper_fast_grasp.student_guard import StudentGuard
    actor = SimpleNamespace(scene_name=runtime.TOPCAM_SCENE, control_hz=100)
    ctrl = runtime.MitStudent(actor)
    state = SimpleNamespace(q=ctrl.env.start_joints, qd=np.zeros(7), width=.083)
    pose = np.r_[-.4328, -.02784, .022, 1., 0., 0., 0.]
    target = np.r_[state.q, state.width]
    # Reconstructed near the 21:36 stop. Cover the measured and IK sites in both orders.
    tips = np.array([[-.4308, -.02684, .0571], [-.46185, -.03898, .02626]])
    for sites in (tips, tips[::-1]):
        ctrl.check(state, pose, target, sites, None, pose)
    with pytest.raises(ValueError, match="方块位移边界"):
        ctrl.check(state, pose, target, tips, None, pose + np.r_[.05, np.zeros(6)])
    with pytest.raises(ValueError, match="关节超出模型限位"):
        ctrl.check(state, pose, target + np.r_[10., np.zeros(7)], tips, None, pose)
    slow = runtime.MitStudent(SimpleNamespace(scene_name=runtime.TOPCAM_SCENE, control_hz=50))
    for other in (slow, runtime.MitStudent(None), StudentGuard()):
        with pytest.raises(ValueError, match="下探偏离方块"):
            other.check(state, pose, target, tips, None, pose)


def test_v5_rejects_old_four_axis_actor(runtime):
    import torch
    ctrl = runtime.MitStudent(lambda _: torch.zeros(4))
    state = SimpleNamespace(q=ctrl.env.start_joints, width=.076)
    with pytest.raises(ValueError, match='动作无效'):
        ctrl.predict(state, np.r_[ctrl.env.layout_center, .02, 1., 0., 0., 0.])


def test_empty_gripper_still_aborts_upward_motion(runtime):
    import torch
    ctrl = runtime.MitStudent(lambda _: torch.tensor([0., 0., .03, 0., -.34]))
    state = SimpleNamespace(q=ctrl.env.start_joints, width=.033)
    with pytest.raises(ValueError, match='空夹'):
        ctrl.predict(state, np.r_[ctrl.env.layout_center, .02, 1., 0., 0., 0.])


def test_audit_uses_grasp_outcome_without_open_first(runtime):
    from sim.piper_fast_grasp.train_mit_student import complete
    row = dict(stationary_finish_s=3., top_touch=False, table=False, blocked=None)
    assert complete(row)
    for key, value in [('top_touch', True), ('table', True),
                       ('stationary_finish_s', None), ('blocked', 'collision')]:
        assert not complete(dict(row, **{key: value}))


@pytest.mark.parametrize('hz', [50, 100])
def test_velocity_features_use_seconds(runtime, hz):
    pose = np.array([0., 0., .02, 1., 0., 0., 0.])
    def observe(history, x):
        return runtime.observation(history, pose, np.array([x, 0., .09]), np.eye(3), .08, 0., 0., hz)
    _, progress = observe(None, 0.)
    features, _ = observe(progress, .25/hz)
    np.testing.assert_array_equal(features[3:6], [1., 0., 0.])


@pytest.mark.parametrize('hz', [50, 100])
def test_mit_no_js_no_advance_without_ack(runtime, monkeypatch, hz):
    m = runtime
    import torch
    def actor(_):
        return torch.tensor([.0, .0, -.031, .0, .82])
    actor.control_hz = hz
    ctrl = m.MitStudent(actor)
    assert ctrl.max_steps == 9*hz
    monkeypatch.setattr(m.mujoco, 'mj_forward', lambda *args: pytest.fail('MIT only needs kinematics'))
    env = ctrl.env
    clock = SimpleNamespace(now=1.)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(student_trial, 'time', clock)
    state = SimpleNamespace(q=env.start_joints.tolist(), qd=[0.]*7, width=.076,
                            ready=True, js_ready=False, stamp=clock.now, effort=0.)
    pose = np.r_[env.layout_center, .02, 1., 0., 0., 0.]
    area = SimpleNamespace(center=pose[:3], half_span=np.array([.025, .045]))
    targets = []

    def rpc(op, **kw):
        if op == 'start':
            assert kw['profile'] == m.PROFILE
            assert kw['control_hz'] == hz
            return [*state.q, state.width]
        if op == 'target':
            targets.append(kw)
            if len(targets) == 1:
                return 'wait_for_pose'

    trial = student_trial.StudentTrial(ctrl, area, rpc)
    trial.start('run', state, pose, clock.now)
    def tick(current):
        clock.now += .02
        state.stamp = clock.now
        trial.tick(state, current, clock.now)
    tick(None)
    assert not targets
    state.qd[0] = 3.5
    tick(pose)
    assert len(targets) == 1 and ctrl.progress is None
    tick(pose)
    assert ctrl.progress is not None and trial.steps == 1
    assert trial.ref[7]-state.width == pytest.approx(.16/hz)
    np.testing.assert_array_equal(trial.ref[:7], targets[-1]['ik_target'][:7])
    state.ready, state.js_ready = False, True
    with pytest.raises(ValueError, match='MIT'):
        tick(pose)


def test_direct_ik_from_rest_and_while_tracking():
    state = SimpleNamespace(q=np.zeros(7), width=.076)
    ref = np.r_[state.q, state.width]
    for angle in (.135, -.09):
        desired = np.r_[np.full(7, angle), .09]
        target = student_trial.mit_waypoint(desired, ref, state, .02)
        np.testing.assert_array_equal(target[:7], desired[:7])
        assert target[7] - ref[7] <= .00320001
        ref = target


@pytest.fixture
def bridge(monkeypatch):
    pytest.importorskip('pyAgxArm')
    root = Path(__file__).resolve().parents[1]
    for folder in ('scripts', 'dual_arm_teleop/scripts'):
        monkeypatch.syspath_prepend(str(root/folder))
    import student_policy_bridge
    from student_feedback import Feedback
    monkeypatch.setattr(student_policy_bridge, 'time', SimpleNamespace(monotonic=lambda: 1.))
    state = Feedback([0.]*7, [0.]*7, .076, 0., True, 1.)
    pub = Mock()
    session = student_policy_bridge.PolicyJS(lambda: state, pub, Mock(), Mock())
    session.enter('mit_sysid_121443_v5')
    return session, state, pub


def test_bridge_mit_only_and_hold(bridge):
    session, state, pub = bridge
    target = [.135]+[0.]*6+[.078]
    session.target(dict(target=target, image_time=1.))
    session.hold('S', keep_target=True)
    assert [call.kwargs['mode'] for call in pub.call_args_list] == ['direct_mit']*3
    assert pub.call_args.args[0] == target
    session.enter('mit_sysid_121443_v5')
    session.path.sweep.assert_not_called()
    state.ready, state.js_ready = False, True
    with pytest.raises(ValueError, match='模式'):
        session.target(dict(target=target, image_time=1.))
    assert pub.call_count == 4


def test_bridge_100hz_jaw_step(bridge):
    session, state, pub = bridge
    session.hold()
    with pytest.raises(ValueError, match='频率'):
        session.enter('under2s_spatial_03', control_hz=100)
    session.enter('mit_sysid_121443_v5', control_hz=100)
    with pytest.raises(ValueError, match='1.6 mm'):
        session.target(dict(target=[*state.q, .078], image_time=1.))
    session.target(dict(target=[*state.q, .0776], image_time=1.))
    assert pub.call_count == 4


def test_bridge_sweeps_only_js(bridge):
    session, state, pub = bridge
    session.target(dict(target=[*state.q, state.width], image_time=1.))
    session.hold()
    session.path.sweep.assert_not_called()
    state.js_ready = True
    session.enter()
    session.target(dict(target=[*state.q, state.width], image_time=1.))
    session.path.sweep.assert_called_once()


def test_js_and_homing_sweep_keeps_wrist_clearance(bridge):
    pytest.importorskip('pinocchio')
    from student_start_pose import StartPath
    path = StartPath(reserve_cube=False)
    a, b, c = (path.goal.copy() for _ in range(3))
    a[5:], b[5:], c[5:] = [.65, 1.4], [.8, 1.45], [.92, 1.5]
    assert path.sweep(a, b, .076) > 1
    with pytest.raises(ValueError, match='link5_0 / flange_link_0'):
        path.sweep(b, c, .076)


def test_direct_mit_preserves_speed_validity_and_jaw_tracking(bridge, monkeypatch):
    pytest.importorskip('rclpy')
    import student_right_bridge as sender
    monkeypatch.setattr(sender, 'time', SimpleNamespace(monotonic=lambda: 1.))
    _, state, _ = bridge
    target = [.135]+[0.]*6+[.078]
    def send(direct=True):
        sender.validate(target, 1., state, change_mode=True, timed=True, direct_mit=direct)
    send()
    with pytest.raises(ValueError, match='偏离'):
        send(False)
    state.qd[0] = 3.5
    send()
    with pytest.raises(ValueError, match='速度'):
        send(False)
    state.qd[0] = np.nan
    with pytest.raises(ValueError):
        send()
    state.qd[0] = 0.
    target[7] = .1
    with pytest.raises(ValueError, match='夹爪'):
        send()


def test_deploy_checks_running_gains_before_mux(bridge, monkeypatch):
    pytest.importorskip('rclpy')
    import student_deploy
    from rclpy.parameter import Parameter
    node, pending = Mock(), Mock()
    node.create_client.return_value.call_async.return_value = pending
    monkeypatch.setattr(student_deploy.rclpy, 'spin_until_future_complete', lambda *a, **k: None)
    values = ['mit_gravity', True, 200., 0., .1, 1., [8., 8., 8., 8., 6., 5., 3.],
              [.8, .8, .8, .7, .5, .4, .3], [1.]*7, 'student_homing_mit_direct_']
    def check():
        pending.result.return_value.values = [Parameter('x', value=v).get_parameter_value() for v in values]
        student_deploy.check_mit_follower(node)
    check()
    values[-1] = ''
    with pytest.raises(ValueError, match='student_direct_mit_prefix'):
        check()
    values[-1] = 'student_homing_mit_direct_'
    values[6][0] = 7.
    with pytest.raises(ValueError, match='follower_mit_kp'):
        check()


def test_stress_holds_then_truncates_a_v112_target(runtime, tmp_path, monkeypatch):
    pytest.importorskip('scipy')
    from sim.piper_fast_grasp.train_mit_student import StressPlant
    gripper = tmp_path/'cal.json'
    gripper.write_text('{"simulated_amplitude": 10.0}')
    monkeypatch.setattr(StressPlant, 'gripper_config', gripper)
    env = StressPlant()
    env.reset(seed=214000)
    home = env.q.copy()
    target = home + .012
    env.target[:7] = target
    env._action_goal(None)
    for _ in range(5):
        env._arm_control(target)
        np.testing.assert_array_equal(env.data.ctrl[env.arm], home)
    env._arm_control(target)
    encoded = np.array([int((q+12.5)*65535/25) for q in target])
    np.testing.assert_allclose(env.data.ctrl[env.arm], encoded*25/65535-12.5, atol=1e-12)
    env.reset(seed=214000)
    np.testing.assert_allclose(env.q, home)
