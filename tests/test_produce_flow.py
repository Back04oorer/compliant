from itertools import groupby

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_flow as flow
from sim.piper_fast_grasp import produce_flow_train as train


@pytest.fixture(scope='module')
def policy():
    checkpoint = flow.OUT/'selected.npz'
    if not checkpoint.exists() or not flow.arc.BASE.exists() or not flow.PRIOR.exists():
        pytest.skip('Local PPO weights required')
    return flow.direct.load(checkpoint)


@pytest.mark.parametrize('name', flow.ppo.NAMES)
def test_single_closed_loop_from_grasp_to_release(name, policy, monkeypatch):
    seed = 571045
    previous = flow.Measured()
    old, _ = previous.trial(name, seed, flow.direct.load(flow.PRIOR)['head'])

    def forbidden(*args, **kwargs):
        pytest.fail('Intermediate target, planning or IK in Flow')

    for method in ('plan', 'move', 'handoff', 'transit', 'solve', 'overhead', 'throw_start', 'act'):
        monkeypatch.setattr(flow.Flow, method, forbidden)
    t = flow.Flow()
    phases = []
    t.record = lambda env, prop, phase: phases.append(phase)
    actions = []
    original = flow.predict

    def trace(weights, x):
        assert weights is policy
        assert x.shape == (flow.OBS,)
        assert x[32:].argmax() == len(actions)
        actions.append(original(weights, x))
        return actions[-1]

    monkeypatch.setattr(flow, 'predict', trace)
    row, batch = t.trial(name, seed, policy)
    assert not batch
    assert [p for p, _ in groupby(phases)] == ['approach', 'descend', 'close', 'swing', 'transfer', 'finish']
    assert np.shape(actions) == (phases.count('swing'), 8)
    assert np.all(np.ptp(actions, axis=0) > .001)
    assert row['placement'] == old['placement']
    assert row['status'] == 'ok' and row['arc'] and not t.monitor.recontact
    assert row['close_to_release_ms'] == len(t.motion)*10 < old['close_to_release_ms']
    assert row['slow_ms'] < old['slow_ms']
    assert row['simultaneous_ms'] > old['simultaneous_ms']
    assert row['peak'] <= flow.arc.fast.MAX_SPEED
    assert row['flight'] == pytest.approx(len(t.path)*flow.toss.DT)
    assert flow.toss.contained(*t.bounds(name))


def test_gripper_output_controls_release(policy, monkeypatch):
    original = flow.predict

    def keep_closed(weights, x):
        action = original(weights, x)
        action[7] = -.95
        return action

    monkeypatch.setattr(flow, 'predict', keep_closed)
    row, _ = flow.Flow().trial('banana', 571045, policy)
    assert 'release' not in row and row['status'] != 'ok' and not row['arc']


def test_ppo_explores_all_motors_and_accounts_for_joint_costs(policy):
    t = flow.Flow()
    row, batch = t.trial('lemon', 571045, policy, learning=True)
    x, actions, mu, reward = map(np.asarray, zip(*batch))
    assert x.shape == (len(batch), flow.OBS)
    assert actions.shape == mu.shape == (len(batch), 8)
    assert np.all(np.std(actions-mu, axis=0) > .001)
    assert np.isfinite(reward).all() and np.isfinite(train.terminal(row, True))
    assert (t.penalties > 0).all()


def test_settling_reward_penalizes_landing_at_wall():
    row = dict(status='ok', arc=True, rise_m=.08, peak=3.4, impact=[-.33, -.45, .05])
    centered = train.terminal(dict(row, end=[-.33, -.46, .05]), True)
    edge = train.terminal(dict(row, end=[-.1, -.61, .05]), True)
    assert centered > edge


def test_incline_measures_table_plane_not_just_forward_speed():
    v = np.array([[.3, -.4, .1], [0., -.5, 0.], [0., -.1, .01],
                  [0., -.4, .4], [0., 0., .4], [.4, 0., -.1]])
    metrics = flow.carry_metrics(v)
    assert metrics['shallow_ms'] == 30
    assert metrics['shallow_cm'] == pytest.approx(1.4)
    assert metrics['horizontal_cm'] == pytest.approx(1.9)
    assert flow.elevation(v)[3] == pytest.approx(45.)
    assert flow.incline_cost(v[0]) > 0
    assert flow.incline_cost(v[3]) == 0
    assert flow.incline_cost(v[1]) == flow.incline_cost([.5, 0., 0.])


def test_penalty_stops_at_actual_separation(policy):
    t = flow.Flow()
    _, original = t.trial('carrot', 571045, policy, learning=True)
    t.incline = True
    _, revised = t.trial('carrot', 571045, policy, learning=True)
    assert t.release_tick and len(revised) > t.release_tick
    changes = np.array([a[-1]-b[-1] for a, b in zip(original, revised, strict=True)])
    np.testing.assert_allclose(changes[:t.release_tick], [1.25*flow.incline_cost(v) for v in t.motion])
    assert np.max(changes) > 0.
    assert np.all(changes[t.release_tick:] == 0.)


def test_compare_with_flow_on_same_placement(policy):
    t = flow.Flow()
    row, _ = t.trial('banana', 571045, policy)
    assert row['shallow_cm'] > 5 and row['fruit']['shallow_cm'] > 5
    assert len(t.held_com) == t.release_tick+1
    assert row['fruit']['shallow_cm'] == pytest.approx(row['shallow_cm'], abs=1.)
    assert train.evaluation_stats([row])['fruit']['shallow_cm'] == round(row['fruit']['shallow_cm'], 4)


@pytest.mark.parametrize('name', flow.ppo.NAMES)
def test_incline_ppo_and_fruit_motion_same_demo_placement(name, policy, monkeypatch):
    checkpoint = flow.INCLINE/'selected.npz'
    if not checkpoint.exists():
        pytest.skip('Local incline PPO weights required')

    def forbidden(*args, **kwargs):
        pytest.fail('No planner or intermediate setpoint permitted')

    for method in ('plan', 'move', 'handoff', 'transit', 'solve', 'overhead', 'throw_start'):
        monkeypatch.setattr(flow.Flow, method, forbidden)
    t = flow.Flow()
    baseline, _ = t.trial(name, 571045, policy)
    row, _ = t.trial(name, 571045, flow.direct.load(checkpoint))
    assert row['placement'] == baseline['placement']
    assert row['status'] == 'ok' and not t.monitor.recontact
    assert row['peak'] <= flow.arc.fast.MAX_SPEED
    assert row['slow_ms'] == 0 and row['close_to_release_ms'] <= baseline['close_to_release_ms']+20
    for old, new in [(baseline, row), (baseline['fruit'], row['fruit'])]:
        assert new['shallow_cm'] < old['shallow_cm']
        assert new['low_angle_deg'] > old['low_angle_deg']+8.
