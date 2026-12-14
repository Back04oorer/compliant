"""Offline checks for NEXT replay. No recordings or hardware needed."""
import numpy as np
import pytest

h5py = pytest.importorskip('h5py')
mj = pytest.importorskip('mujoco', minversion='4.1')
pytest.importorskip('mujoco.sysid')

from sim.piper_fast_grasp import next_sysid as sid
from sim.piper_fast_grasp.next_sysid_sessions import load_sessions


def episode(n):
    q = np.tile([0., .2, 0., 1.5, 0., 0., .7], (n, 1))
    return sid.Episode('step', np.arange(n)*10_000_000, q, np.zeros_like(q), q.copy())


def test_replay_is_causal_and_does_not_reinitialize_from_measurements():
    a, b = episode(10), episode(14)
    b.u[4:, 1] += .15
    b.q[1:, 1] += .3
    r = sid.Replay([a, b])
    p = sid.nominal(sid.ARM_KP, sid.ARM_KD)
    base, step = r.simulate(p, (0, 1))
    np.testing.assert_allclose(base[:5], step[:5], atol=1e-12)
    assert step[5, 1] > base[5, 1]
    np.testing.assert_allclose(r.simulate(p, (1,))[0], step, atol=1e-12)
    delayed = r.simulate(dict(p, delay_ms=10.), (1,))[0]
    np.testing.assert_allclose(delayed[:6], base[:6], atol=1e-12)
    assert delayed[6, 1] > base[6, 1]


def test_fk_and_summary_exclude_start_and_use_rotation_angle():
    e = episode(5)
    r = sid.Replay([e])
    sim = e.q.copy()
    sim[1:, 0] += np.deg2rad(1.)
    s = sid.errors(r, e, sim)
    metrics = sid.summarize([s], [e], [0])
    assert metrics['n'] == 4
    assert metrics['q_rmse_deg'] == pytest.approx(1/np.sqrt(7))
    assert metrics['rotation_rmse_deg'] == pytest.approx(1.)
    d = mj.MjData(r.model)
    d.qpos[r.qa] = e.q[0]
    mj.mj_forward(r.model, d)
    radius = np.linalg.norm(d.site('jaw_center').xpos[:2] - d.joint('joint1').xanchor[:2])
    assert metrics['tcp_rmse_mm'] == pytest.approx(2000*radius*np.sin(np.deg2rad(.5)))


def recording(path, start=0, count=8, binding='arm-1'):
    with h5py.File(path, 'w') as f:
        f.attrs.update(complete=True, mode='mit', hz=100, gain=np.ones(7),
                       nero_schema='nero_v112_next_100hz_v1', session_name='free_motion',
                       binding=binding)
        for i in range(count):
            g = f.create_group(f'ep_{i:04d}')
            for field in sid.FIELDS:
                g[field + '/data'] = np.zeros((50, 7))
                g[field + '/timestamps'] = (start+50*i+np.arange(50))*10_000_000
    return path


def test_input_rejects_a_desynchronized_channel(tmp_path):
    path = recording(tmp_path/'example.h5')
    assert len(sid.read_h5(path)) == 8
    with h5py.File(path, 'a') as f:
        f['ep_0006/joint_cmd/timestamps'][9] += 1
    with pytest.raises(ValueError, match='ep_0006/joint_cmd'):
        sid.read_h5(path)


def test_sessions_use_separate_files_with_distinct_names_and_no_overlap(tmp_path):
    a = recording(tmp_path/'a.h5', count=2)
    b = recording(tmp_path/'b.h5', start=100, count=1)
    c = recording(tmp_path/'c.h5', start=150, count=3)
    eps, groups, train, test = load_sessions([a, b], c)
    assert train == (0, 1, 2) and test == groups['c'] == (3, 4, 5)
    assert len({e.name for e in eps}) == len(eps) == 6
    with pytest.raises(ValueError, match='overlap'):
        load_sessions([a, b], a)
    other = recording(tmp_path/'other.h5', start=400, binding='arm-2')
    with pytest.raises(ValueError, match='bindings'):
        load_sessions([a], other)


def test_multi_session_parameters_include_j1_and_keep_pilot_defaults():
    x = sid.parameters(fit_j1=True).as_vector()
    x[0] = np.log(150.)
    all_axes = sid.decode(x, fit_j1=True)
    pilot = sid.decode(sid.parameters().as_vector())
    assert all_axes['kp'][0] == pytest.approx(150.)
    assert pilot['kp'][0] == sid.MIT_KP[0]
    for key in ('kp', 'kv', 'frictionloss', 'armature'):
        np.testing.assert_allclose(all_axes[key][1:], pilot[key][1:])


def test_multi_batch_replay_matches_individual_replay_and_counts_thresholds():
    eps = [episode(i+12) for i in range(6)]
    for i, e in enumerate(eps):
        e.u[5:, 0] += i*.01
    r = sid.Replay(eps)
    p = sid.decode(sid.parameters(True).as_vector(), True)
    order = (2, 0, 1, 5, 4, 3)
    for idx, sim in zip(order, r.simulate(p, order)):
        np.testing.assert_allclose(sim, r.simulate(p, (idx,))[0], atol=1e-12)
    e = episode(5)
    s = dict(q=np.zeros((5, 7)), angle_deg=np.zeros(5), pos_mm=np.array([0., 2., 3., 5., 11.]))
    stats = sid.summarize([s], [e], (0,))
    assert stats['tcp_within_mm'] == {'2': 1, '3': 2, '5': 3, '10': 3}
