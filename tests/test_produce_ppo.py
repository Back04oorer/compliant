import itertools

import numpy as np
import pytest

pytest.importorskip('mujoco')
torch = pytest.importorskip('torch')
from sim.piper_fast_grasp import produce_ppo as ppo


def test_finite_session_advantages_do_not_cross_reset():
    a = ppo.advantages([1., 2., -10.], np.array([.2, .5, 1.]), [2, 1], gamma=.9, lam=1.)
    np.testing.assert_allclose(a, [2.6, 1.5, -11.])


def test_mask_and_numpy_actor_agree_with_torch():
    torch.manual_seed(42)
    nets = [ppo.network(k) for k in ppo.DIMS]
    t = ppo.ProducePPO()
    t.reset(30003)
    agent = ppo.Agent(ppo.weights_of(nets), 0)
    for phase in range(3):
        mask = [True, False, True]
        actual = agent.act(t, phase, 'carrot', mask)
        x = torch.tensor(agent.trace[-1][1][None])
        with torch.no_grad():
            dist = ppo.distribution(phase, nets[phase], x)
            if phase == ppo.SELECT:
                assert dist.probs[0, 1] == 0
                assert actual == dist.probs.argmax().item()
            else:
                np.testing.assert_allclose(actual, dist.mean.tanh().numpy()[0], atol=1e-6)


def test_physical_handoff_and_fair_order():
    t = ppo.ProducePPO()
    rows = list(ppo.rollout(t, None, 500, 6))
    assert len(rows) == 6
    assert all(r['status']=='ok' and r['flight'] >= .09 and r['travel'] >= .065 for r in rows)
    assert all(r['target_error'] <= .03 and r['tip_error'] <= .015 for r in rows)
    assert all(a['next'] == b['name'] != a['name'] for a, b in zip(rows, rows[1:]))
    for i in (0, 3):
        assert set(r['name'] for r in rows[i:i+3]) == set(ppo.NAMES)
    assert t.d.time == pytest.approx(.75+sum(r['elapsed'] for r in rows))
    assert np.linalg.norm(t.d.qpos[t.pos]-t.home) > .05


def test_on_policy_update_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    actors = [ppo.network(k) for k in ppo.DIMS]
    critics = [ppo.network(1) for _ in actors]
    opts = [torch.optim.Adam(itertools.chain(a.parameters(), v.parameters()), lr=.001)
            for a, v in zip(actors, critics)]
    original = ppo.weights_of(actors)
    t = ppo.ProducePPO()
    batches = []
    for seed in range(2):
        rows = list(ppo.rollout(t, original, seed, 3, True))
        trace = t.agent.trace
        if trace[-1][0] == ppo.SELECT:
            trace.pop()
        batches.append((rows, trace))
    metrics = ppo.update(actors, critics, opts, batches)
    assert metrics['decisions'] > 3 and len(metrics['losses']) == 3
    checkpoint = tmp_path/'actor.pt'
    torch.save(dict(config=dict(prior=ppo.PRIOR), actors=[m.state_dict() for m in actors]), checkpoint)
    restored = ppo.load(checkpoint)
    for a, b in zip(original['nets'], restored['nets']):
        assert not np.array_equal(a[-2], b[-2])
        assert np.isfinite(b[-2]).all()


def test_wrong_prior_rejected(tmp_path):
    path = tmp_path/'wrong.pt'
    torch.save(dict(config=dict(prior={})), path)
    with pytest.raises(ValueError, match='prior'):
        ppo.load(path)


def test_shared_tray_checks_and_original_timing():
    t = ppo.toss.Table()
    original = list(ppo.toss.session(t, ppo.PRIOR, 30009, 3))
    assert [r['elapsed'] for r in original] == [4.48, 4.49, 4.50]
    assert all(r['status'] == 'ok' and r['home_error'] <= .03 for r in original)
    assert ppo.ProducePPO.cycle is ppo.toss.Table.cycle


def test_prior_checkpoint_keeps_original_action_mapping():
    torch.set_num_threads(1)
    torch.manual_seed(70000)
    nets = [ppo.network(d) for d in ppo.DIMS]
    weights = ppo.weights_of(nets, version=1)
    t = ppo.ProducePPO()
    rows = list(ppo.rollout(t, weights, 82000, 3))
    assert [r['name'] for r in rows] == ['lemon', 'banana', 'carrot']
    assert t.agent.version == 1
    assert ppo.summary([rows])['complete'] == 1


def test_long_session_checkpoint_preferred_unless_explicit(tmp_path):
    short, long = tmp_path/'best.pt', tmp_path/'long.pt'
    assert ppo.selected_checkpoint(tmp_path, None) == short
    long.touch()
    assert ppo.selected_checkpoint(tmp_path, None) == long
    assert ppo.selected_checkpoint(tmp_path, short) == short


def test_live_rollout_keeps_only_pending_decision():
    t = ppo.ProducePPO()
    stream = ppo.rollout(t, None, 500, None)
    for row in itertools.islice(stream, 3):
        assert row['status'] == 'ok'
        assert len(t.agent.trace) == 1
        assert t.agent.trace[0][0] == ppo.SELECT
