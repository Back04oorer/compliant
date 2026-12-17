import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_servo as servo


def test_continuous_control_without_trajectory_or_pose_ik(monkeypatch):
    t = servo.Servo()
    t.monitor = servo.JointStats()

    def forbidden(*args, **kwargs):
        pytest.fail('servo called a trajectory or pose IK helper')

    for attr in ('plan', 'solve', 'transit', 'handoff', 'overhead', 'move'):
        monkeypatch.setattr(t, attr, forbidden)
    monkeypatch.setattr(servo.ppo.toss, 'smooth', forbidden)
    rows = list(servo.fast.run(t, None, 500, 6))
    assert len(rows) == 6
    assert all(r['status'] == 'ok' and r['observed'] == 123 for r in rows)
    assert all(r['tip_error'] <= .015 and r['target_error'] <= .03 for r in rows)
    for i in (0, 3):
        assert {r['name'] for r in rows[i:i+3]} == set(servo.ppo.NAMES)
    report = servo.joint_summary([t.monitor.result()])
    assert report['samples'] == round(rows[-1]['verified_s']*1000)
    assert report['above_4_ms'] == [0]*7
    assert max(report['speed_rad_s']['peak']) == max(r['peak'] for r in rows)
    assert report['speed_rad_s']['rms'][2] > .4
    assert max(report['torque_Nm']['peak']) < 50


def test_commands_respond_to_velocity_and_bound_requested_acceleration():
    t = servo.Servo()
    t.reset(500)
    goal = t.d.site_xpos[t.tip].copy()
    still = t.feedback(goal, 0., 16)
    t.d.qvel[t.vel[0]] = 2.
    disturbed = t.feedback(goal, 0., 16)
    assert not np.allclose(still, disturbed)
    assert np.max(np.abs(t.acc)) <= t.accel+1e-10
    assert np.all(disturbed >= t.limits[0]) and np.all(disturbed <= t.limits[1])


def test_joint_rms_weighted_by_physics_steps():
    t = servo.Servo()
    t.reset(500)
    stats = []
    for count, value in [(1, -4.1), (3, 1.)]:
        monitor = servo.JointStats()
        for _ in range(count):
            monitor.sample(t, np.full(7, value))
        stats.append(monitor.result())
    report = servo.joint_summary(stats)
    assert report['above_4_ms'] == [1]*7
    assert report['speed_rad_s']['peak'] == [4.1]*7
    np.testing.assert_allclose(report['speed_rad_s']['rms'], np.sqrt((4.1**2+3)/4))
