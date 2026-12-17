from collections import deque
from itertools import islice
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_toss as toss


@pytest.fixture
def policy():
    return json.loads(Path(toss.__file__).with_suffix('.json').read_text())


def test_continuous_mixed_refill(policy):
    t = toss.Table()
    rows = list(toss.session(t, policy, 30000, 6))
    assert len(rows) == 6
    assert t.d.time == pytest.approx(.75 + sum(r['elapsed'] for r in rows))
    for name in toss.NAMES:
        pair = [row for row in rows if row['name'] == name]
        assert len(pair) == 2
        assert pair[0]['start'] != pair[1]['start']
    for row in rows:
        assert row['status'] == 'ok'
        assert row['lift'] >= .1
        assert row['flight'] >= .09 and row['travel'] >= .065
        assert row['home_error'] <= .03


def test_feed_changes_only_the_requested_body():
    t = toss.Table()
    t.reset(8)
    q, v, before = t.d.qpos.copy(), t.d.qvel.copy(), t.d.time
    j = t.m.joint('banana_free')
    t.feed('banana')
    k, u = j.qposadr[0], j.dofadr[0]
    q[k:k+7] = t.d.qpos[k:k+7]
    v[u:u+6] = 0
    np.testing.assert_array_equal(t.d.qpos, q)
    np.testing.assert_array_equal(t.d.qvel, v)
    assert t.d.time == before


def test_empty_table_and_queued_repeats(policy):
    t = toss.Table()
    requests = deque()
    events = []

    def inject(t, name, phase):
        if phase == 'idle' and not events:
            requests.append('lemon')
        if phase == 'lift' and 'lift' not in events:
            requests.extend(['lemon', 'banana', 'carrot'])
        events.append(phase)
        assert len(events) < 3000

    t.frame = inject
    rows = list(islice(toss.manual_session(t, policy, 30001, requests), 4))
    assert [row['name'] for row in rows] == ['lemon', 'lemon', 'banana', 'carrot']
    assert all(row['status'] == 'ok' for row in rows)
    assert 'settling' in events


def test_failed_grip_stops_without_refill(policy):
    t = toss.Table()
    name = next(toss.mixed_order(30000))
    policy[name][3] = .084
    rows = list(toss.session(t, policy, 30000, 3))
    assert len(rows) == 1
    assert rows[0]['status'] == 'grasp'
    assert rows[0]['flight'] == 0


def test_tray_checks_extents():
    assert toss.contained([-.6, -.57], [-.2, -.31])
    assert not toss.contained([-.62, -.57], [-.2, -.31])


def test_preview_keyboard_loop_without_window(monkeypatch, policy, capsys):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import mujoco.viewer as viewer
    import time

    messages = []
    frames = []

    def launch(model, data, key_callback, **kwargs):
        key_callback(ord('B'))
        key_callback(ord('C'))
        key_callback(ord('L'))
        return nullcontext(SimpleNamespace(
            cam=toss.mujoco.MjvCamera(), is_running=lambda: len(frames) < 1470,
            set_texts=messages.append, sync=lambda state_only: frames.append(state_only)))

    monkeypatch.setattr(viewer, 'launch_passive', launch)
    monkeypatch.setattr(time, 'sleep', lambda delay: None)
    assert toss.preview(policy, 30000, True)
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [row['name'] for row in rows] == list(toss.NAMES)
    assert '3 caught' in messages[-1][-1]
    assert len(messages) < 15 and all(frames)


def test_shared_mat_is_one_region_and_props_fit_after_settling():
    from itertools import combinations
    from sim.piper_fast_grasp import produce_layout as layout

    t = toss.Table()
    mat = t.m.geom('shared_mat')
    np.testing.assert_allclose(mat.size[:2]*2, [.30, .40])
    assert not any(name.startswith('lane_') for name in t.names)
    positions = {name: [] for name in toss.NAMES}
    for seed in range(32):
        t.reset(seed)
        assert not t.lanes
        for name in toss.NAMES:
            positions[name].append(t.d.body(name).xpos[:2].copy())
            visual = t.m.geom(name+'_visual')
            mesh = t.m.mesh(visual.dataid[0])
            start = mesh.vertadr[0]
            vertices = t.m.mesh_vert[start:start+mesh.vertnum[0]]
            g = t.d.geom(visual.id)
            world = vertices @ g.xmat.reshape(3, 3).T + g.xpos
            assert np.all(np.abs(world[:, :2]-mat.pos[:2]) <= mat.size[:2])
            assert t.contacts(name) == ({'grasp_table'}, None)
        for a, b in combinations(toss.NAMES, 2):
            pa, pb = t.placements[a], t.placements[b]
            obj_a, jaw_a = layout.rectangles(a, pa[:2], pa[2])
            obj_b, jaw_b = layout.rectangles(b, pb[:2], pb[2])
            assert layout.separate(obj_a, obj_b)
            assert layout.separate(jaw_a, obj_b)
            assert layout.separate(obj_a, jaw_b)
    for samples in positions.values():
        xy = np.asarray(samples)
        assert np.ptp(xy[:, 0]) > .06
        assert xy[:, 1].min() < -.09 and xy[:, 1].max() > .07


def test_shared_refill_varies_position_and_replays_deterministically():
    t = toss.Table()

    def replay():
        t.reset(30009)
        rows = []
        for name in islice(toss.mixed_order(30009), 24):
            before = t.placements[name].copy()
            t.feed(name)
            rows.append(t.placements[name]-before)
        return np.array(rows)

    first = replay()
    np.testing.assert_array_equal(first, replay())
    assert np.median(np.linalg.norm(first[:, :2], axis=1)) > .04


def test_legacy_layout_remains_available():
    t = toss.Table(lanes=True)
    t.reset(30000)
    assert 'shared_mat' not in t.names
    for name in toss.NAMES:
        x, y, yaw = t.placements[name]
        assert -.442 <= x <= -.388 and abs(yaw) <= .16
        assert abs(y-toss.LANES[t.lanes[name]]) <= .008
