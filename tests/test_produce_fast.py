import itertools

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_fast as fast


def test_overlapping_handoff_keeps_full_tray_window(monkeypatch):
    t = fast.FastPPO()
    refills, checks, phases = [], [], set()
    feed, bounds = t.feed, t.bounds

    def refill(name):
        refills.append((name, round(t.d.time-t.start_clock, 3)))
        feed(name)

    def check(name):
        checks.append((name, t.pending['observed']))
        return bounds(name)

    def frame(t, name, phase):
        if t.pending:
            phases.add((t.pending['name'] != name, phase))

    monkeypatch.setattr(t, 'feed', refill)
    monkeypatch.setattr(t, 'bounds', check)
    t.frame = frame
    rows = list(fast.run(t, None, 500, 6))
    assert len(rows) == 6 and all(r['status'] == 'ok' for r in rows)
    assert (True, 'descend') in phases
    assert checks == [(r['name'], k) for r in rows for k in range(99, 124)]
    assert refills == [(r['name'], r['verified_s']) for r in rows[:-1]]
    assert all(r['observed'] == 123 and r['post'] < 98 for r in rows)
    assert all(a['next'] == b['name'] != a['name'] for a, b in zip(rows, rows[1:]))
    for i in (0, 3):
        assert set(r['name'] for r in rows[i:i+3]) == set(fast.ppo.NAMES)
    stats = fast.summary([rows])
    assert stats['seconds'] == rows[-1]['verified_s'] == pytest.approx(t.d.time-.75)
    assert stats['peak'] <= 5. and stats['verified_median'] < 2.5
    assert t.pending is None


@pytest.mark.parametrize('count', [1, 3])
def test_tray_miss_stops_refill_even_during_next_pick(monkeypatch, count):
    t = fast.FastPPO()
    monkeypatch.setattr(t, 'feed', lambda name: pytest.fail('refilled before verification'))
    monkeypatch.setattr(fast.toss, 'contained', lambda lo, hi: False)
    rows = list(fast.run(t, None, 500, count))
    assert len(rows) == 1
    assert rows[0]['status'] == 'outside' and rows[0]['observed'] == 99
    assert 'verified_s' not in rows[0]
    assert fast.summary([rows])['seconds'] == pytest.approx(t.d.time-.75)


def test_joint_speed_guard_detects_subtick_peak(monkeypatch):
    t = fast.FastPPO()
    t.reset(500)
    samples = iter([0., 5.1] + [0.]*8)

    def simulate(m, d):
        d.qvel[t.vel] = next(samples)

    monkeypatch.setattr(fast.mujoco, 'mj_step', simulate)
    with pytest.raises(fast.SpeedLimit):
        t.advance()
    assert t.peak == 5.1 and np.all(t.d.qvel[t.vel] == 0.)


def test_unbounded_run_only_reports_verified_throws():
    t = fast.FastPPO()
    for row in itertools.islice(fast.run(t, None, 500, None), 3):
        assert row['status'] == 'ok' and row['observed'] == 123
        assert len(t.agent.trace) == 1
