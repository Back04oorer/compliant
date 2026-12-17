import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_dr as dr


def test_resets_are_paired_without_drift_or_disclosing_plant_gain():
    t = dr.Randomized()
    nominal = t.kp.copy()
    t.reset(360001)
    saved = {key: getattr(t.m, key).copy() for key in dr.FIELDS}
    first = t.profile
    initial = {key: val.copy() for key, val in t.placements.items()}
    assert not np.allclose(t.m.actuator_gainprm[:7, 0], nominal)
    np.testing.assert_array_equal(t.kp, nominal)
    for i, n in enumerate(dr.ppo.NAMES):
        b = t.m.body(n).id
        assert t.m.body_mass[b] == pytest.approx(first['mass'][i]*t.original['body_mass'][b])
        np.testing.assert_allclose(t.m.body_inertia[b], t.original['body_inertia'][b]*first['mass'][i])
    t.reset(360002)
    assert first != t.profile
    t.reset(360001)
    assert first == t.profile
    for key, val in saved.items():
        np.testing.assert_array_equal(getattr(t.m, key), val)
    t.strength = 0.
    t.reset(360001)
    for key in dr.FIELDS:
        np.testing.assert_array_equal(getattr(t.m, key), t.original[key])
    for name, xy in initial.items():
        np.testing.assert_array_equal(t.placements[name], xy)


def test_bias_follows_prop_without_moving_physics():
    t = dr.Randomized()
    t.groups = ('vision',)
    t.reset(2100)
    for key in dr.FIELDS:
        np.testing.assert_array_equal(getattr(t.m, key), t.original[key])
    truth = t.d.qpos.copy()
    obs, _ = dr.ppo.pose(t, 'lemon')
    noise = t.measurement_bias['lemon'].copy()
    np.testing.assert_allclose(obs-t.d.body('lemon').xpos, noise[:3])
    np.testing.assert_array_equal(t.d.qpos, truth)
    assert np.linalg.norm(noise) > 0
    assert np.all(np.abs(noise) <= [.003, .003, .0015, np.deg2rad(3.)])
    t.feed('lemon')
    assert not np.array_equal(noise, t.measurement_bias['lemon'])


def test_command_lag_is_applied_in_physics_not_observation(monkeypatch):
    t = dr.Randomized()
    t.reset(360001)
    t.delay = 4.
    t.groups = ()
    old = t.d.ctrl.copy()
    t.d.ctrl[0] += .004
    new = t.d.ctrl.copy()
    calls = []
    step = dr.mujoco.mj_step

    def record(m, d):
        calls.append(d.ctrl.copy())
        step(m, d)

    monkeypatch.setattr(dr.mujoco, 'mj_step', record)
    t.advance()
    np.testing.assert_array_equal(calls, [old]*4+[new]*6)
    assert t.delays[4] == 1


def test_zero_strength_matches_direct_rollout_and_unmodified_criteria():
    if not dr.BASE.exists() or not dr.fast.CHECKPOINT.exists():
        pytest.skip('requires local training artifacts')
    t, base = dr.Randomized(), dr.direct.Direct()
    t.strength = 0.
    t.actor = base.actor = dr.direct.load(dr.BASE)
    weights = dr.ppo.load(dr.fast.CHECKPOINT)
    rows, old = [list(dr.fast.run(table, weights, 102000, 3)) for table in (t, base)]
    assert len(rows) == len(old) == 3
    for r, prior in zip(rows, old):
        assert r['observed'] == 123 and r['tip_error'] <= .015
        r['tip_error'] = r.pop('sensed_error')
        assert r == prior


def test_jaw_extension_preserves_initial_actor():
    torch = pytest.importorskip('torch')
    from sim.piper_fast_grasp import produce_direct_train as train
    before, _ = train.networks()
    after, _ = train.networks(16)
    state = train.weights(before)
    state['jaw.0.weight'] = np.pad(state['jaw.0.weight'], ((0, 0), (0, 2)))
    after.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    x = torch.randn(8, dr.direct.OBS)
    torch.testing.assert_close(before(x), after(x))
    np.testing.assert_allclose(after(x)[0].detach().numpy(), dr.direct.predict(state, x[0].numpy()), atol=1e-6)


def test_long_policy_still_uses_eight_actions_and_verifies_under_noise(monkeypatch):
    checkpoint = dr.OUT/'long.npz'
    if not checkpoint.exists() or not dr.fast.CHECKPOINT.exists():
        pytest.skip('requires trained local weights')

    def forbidden(*args, **kwargs):
        pytest.fail('a teacher or motion planner supplied an action')

    for attr in ('plan', 'move', 'solve', 'transit', 'handoff'):
        monkeypatch.setattr(dr.Randomized, attr, forbidden)
    for attr in ('feedback', 'motor', 'commands'):
        monkeypatch.setattr(dr.servo.Servo, attr, forbidden)
    t = dr.Randomized()
    t.actor = dr.direct.load(checkpoint)
    assert t.actor['jaw.0.weight'].shape[1] == 16
    rows = list(dr.fast.run(t, dr.ppo.load(dr.fast.CHECKPOINT), 410000, 6))
    assert len(rows) == 6 and all(row['status'] == 'ok' for row in rows)
    assert all(row['observed'] == 123 and row['tip_error'] <= .015 for row in rows)
    assert t.samples[-1][1].shape == (8,)
    assert t.delays.sum() == round(100*rows[-1]['verified_s'])
    assert np.count_nonzero(t.delays) > 1
