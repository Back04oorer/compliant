"""Paired frozen-policy comparison without local robot or checkpoint files."""
import numpy as np
import pytest

pytest.importorskip('gymnasium')
pytest.importorskip('torch')
pytest.importorskip('scipy')
mj = pytest.importorskip('mujoco')

from sim.piper_fast_grasp import sysid_grasp_eval as audit
from sim.piper_fast_grasp.model import ARM_KD, ARM_KP


@pytest.fixture
def arms(tmp_path, monkeypatch):
    config = tmp_path/'gripper.json'
    config.write_text('{"simulated_amplitude":10.0}')
    parameters = dict(kp=[170.]*7, kv=[12.]*7, armature=[.102]*7,
                      frictionloss=[.35]*7, delay_ms=1e-9)
    monkeypatch.setattr(audit.open_first_eval.AuditEnv, 'gripper_config', config)
    monkeypatch.setattr(audit, 'environments', {}, raising=False)
    monkeypatch.setattr(audit.torch, 'set_num_threads', lambda _: None)
    audit.init_worker(config, parameters)
    yield audit.environments, parameters
    for env in audit.environments.values():
        env.close()


def test_only_arm_parameters_and_selected_lead_change(arms):
    envs, p = arms
    original, fitted, matched = [envs[k] for k in audit.CASES]
    np.testing.assert_allclose(original.kp, ARM_KP)
    np.testing.assert_allclose(fitted.velocity_feedforward, np.divide(ARM_KD, ARM_KP))
    np.testing.assert_allclose(matched.velocity_feedforward, np.divide(p['kv'], p['kp']))
    for e in (fitted, matched):
        m = e.model
        np.testing.assert_allclose(e.kp, p['kp'])
        np.testing.assert_allclose(m.actuator_gainprm[e.arm, 0], p['kp'])
        np.testing.assert_allclose(-m.actuator_biasprm[e.arm, 1], p['kp'])
        np.testing.assert_allclose(-m.actuator_biasprm[e.arm, 2], p['kv'])
        np.testing.assert_allclose(m.dof_armature[e.dofs], p['armature'])
        np.testing.assert_allclose(m.dof_frictionloss[e.dofs], p['frictionloss'])
        np.testing.assert_array_equal(m.actuator_gainprm[e.jaws], original.model.actuator_gainprm[e.jaws])
        np.testing.assert_array_equal(m.opt.gravity, original.model.opt.gravity)
        assert not (m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT)
        e.reset(seed=8)
        ids = e.data.efc_id[e.data.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF]
        np.testing.assert_array_equal(ids, e.dofs)
        with pytest.raises(RuntimeError):
            e.apply_arm_fit(p)


def test_reject_bad_fit_before_model_is_modified(arms):
    envs, p = arms
    env = envs['original']
    for bad in (dict(kp=[0.]*7), dict(kv=[np.nan]*7), dict(armature=[.5]*6),
                dict(frictionloss=[-.1]*7), dict(delay_ms=10.)):
        with pytest.raises(ValueError):
            env.apply_arm_fit({**p, **bad})
        np.testing.assert_array_equal(env.model.actuator_gainprm[env.arm, 0], ARM_KP)


def test_audited_hold_and_order_are_distinct_and_trials_must_match():
    row = dict(seed=1, layout=[0, 0, 0], bias_xy=[0, 0], open_s=.24, ordered=True,
               grasp_s=.9, close_s=.45, close_height_m=.003, first_20cm_s=1.2,
               table=False, top_touch=False, stationary_finish_s=2.4, finish_s=None)
    early = dict(row, ordered=False, close_height_m=.03)
    result = audit.summary([early, row])
    assert result['stable'] == 2 and result['complete'] == 1 and result['under2'] == 0
    assert audit.paired([row], [early])['lost'] == [1]
    with pytest.raises(ValueError, match='Unmatched'):
        audit.paired([row], [dict(row, bias_xy=[0, .01])])
