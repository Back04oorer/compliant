import numpy as np
import pytest

pytest.importorskip('mujoco')
torch = pytest.importorskip('torch')
from sim.piper_fast_grasp import produce_direct as d
from sim.piper_fast_grasp import produce_direct_train as train


def test_independent_actions_and_no_teacher(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('old feedback or planning controller was called')

    for attr in ('plan', 'solve', 'transit', 'handoff', 'overhead', 'move'):
        monkeypatch.setattr(d.Direct, attr, forbidden)
    for attr in ('commands', 'motor', 'feedback'):
        monkeypatch.setattr(d.servo.Servo, attr, forbidden)
    env = d.Direct()
    env.reset(300)
    env.first = True
    env.next_name = 'carrot'
    env.actor = None
    action = np.linspace(-.4, .3, 8, dtype=np.float32)
    monkeypatch.setattr(d, 'predict', lambda actor, x: action)
    phase, q, gap = next(env.commands('carrot', d.ppo.PRIOR['carrot']))
    assert phase == 'approach'
    np.testing.assert_allclose(d.encode(env, q, gap), action, atol=1e-6)
    for i in range(8):
        delta = np.eye(8)[i]*.01
        changed = d.decode(env, action+delta)
        assert np.array_equal(np.r_[q, gap] != np.r_[changed[0], changed[1]], delta != 0)
    assert d.decode(env, np.full(8, 1.8, np.float32))[1] == .084


def test_every_physical_penalty_uses_all_substeps():
    z = np.zeros((10, 7))
    v = z.copy()
    v[1, 2] = 4.5
    idle = d.costs(z, z, z)
    moving = d.costs(v, z, z)
    assert moving[0] > idle[0] and moving[1] > idle[1]
    assert d.costs(z, v, z)[2] > idle[2]
    assert d.costs(z, z, v)[3] > idle[3]
    equal = np.full_like(z, 4.5/np.sqrt(70.))
    assert d.costs(equal, z, z)[0] < moving[0]
    assert d.costs(np.full_like(z, 4.5), z, z).sum() > moving.sum()


def test_advantage_does_not_cross_session():
    adv = train.advantages(np.array([1., 2., -7.]), np.zeros(3), [2, 1], gamma=1., lam=1.)
    np.testing.assert_allclose(adv, [3., 2., -7.])


def test_both_actor_heads_update_and_round_trip(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    actor, value = train.networks()
    opts = [torch.optim.Adam(m.parameters(), lr=1e-5) for m in (actor, value)]
    before = train.weights(actor)
    x = torch.randn(128, d.OBS)
    y = actor(x).detach().numpy()
    np.testing.assert_allclose(y[0], d.predict(before, x[0].numpy()), atol=1e-6)
    rng = np.random.default_rng(41)
    a = y+d.STD*rng.normal(size=y.shape)
    batch = np.column_stack((x.numpy(), a, y, rng.normal(size=len(x)))).astype(np.float32)
    metric = train.update(actor, value, opts, [batch], 'cpu')
    assert metric['actor_steps'] and np.isfinite(metric['kl'])
    path = tmp_path/'direct.npz'
    train.save(path, actor)
    after = d.load(path)
    for key in ('arm.6.weight', 'jaw.4.weight'):
        assert np.all(np.any(after[key] != before[key], axis=1))


def test_focus_preserves_limits_and_penalizes_peaks():
    v = np.zeros((10, 7))
    a = np.zeros_like(v)
    tau = np.zeros_like(v)
    v[1, 2], a[2, 0], tau[3, 1] = 3.8, -49., 33.
    std = d.costs(v, a, tau)
    high = d.costs(v, a, tau, focus=True)
    assert np.all(high[:4] > std[:4])
    assert high[-1] == std[-1]


def test_trained_actor_controls_contact_and_transfer_without_teacher(monkeypatch):
    path = d.FINAL/'selected.npz'
    if not path.exists() or not d.fast.CHECKPOINT.exists():
        pytest.skip('requires local training artifacts')

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected motion planning or teacher action')

    for attr in ('solve', 'plan', 'transit', 'move', 'handoff'):
        monkeypatch.setattr(d.Direct, attr, forbidden)
    for attr in ('commands', 'feedback', 'motor'):
        monkeypatch.setattr(d.servo.Servo, attr, forbidden)
    monkeypatch.setattr(d.ppo.toss, 'smooth', forbidden)
    t = d.Direct()
    t.actor = d.load(path)
    t.monitor = d.servo.JointStats()
    rows = list(d.fast.run(t, d.ppo.load(d.fast.CHECKPOINT), 102000, 6))
    assert len(rows) == 6 and all(r['status'] == 'ok' for r in rows)
    assert all(r['observed'] == 123 and r['flight'] >= .09 for r in rows)
    assert len(t.samples) == 1
    assert all(s[0] == d.ppo.SELECT for s in t.agent.trace)
    assert t.monitor.result()['samples'] == int(round(rows[-1]['verified_s']*1000))
