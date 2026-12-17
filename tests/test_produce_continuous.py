import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_continuous as c

pytestmark = pytest.mark.skipif(
    not (c.flow.INCLINE/'selected.npz').exists() or not c.arc.BASE.exists(),
    reason='Local NERO simulation checkpoints required',
)


def test_continuous_without_reset_or_planning(monkeypatch):
    t = c.Continuous(620000)
    before = t.d.time

    def forbidden(*args, **kwargs):
        pytest.fail('Reset or planner called while running')

    for name in ('reset', 'solve', 'plan', 'handoff', 'move', 'transit', 'throw_start'):
        monkeypatch.setattr(t, name, forbidden)
    rows = list(c.run(t, c.Feeder(c.ppo.NAMES, 9)))
    assert [row.name for row in rows] == list(c.ppo.NAMES)*3
    assert [row.index for row in rows] == list(range(1, 10))
    assert t.d.time-before == pytest.approx(t.clock*.01)
    assert t.passed == sum(row.status == 'ok' for row in rows)
    assert t.completed == 9 and not t.deliveries and not t.waiting
    assert t.peak <= c.fast.MAX_SPEED
    assert sum(row.direct_transfer for row in rows) >= 5
    for first, second in zip(rows, rows[1:]):
        assert first.released <= second.placed < first.impact
        assert second.approach < first.verified < second.released
        assert first.verified-first.finish == c.fast.AFTER_SWING


def test_manual_supply_first_wait_then_reuse():
    t = c.Continuous(620000)
    feed = c.Feeder(c.ppo.NAMES, manual=True)
    for _ in range(80):
        feed.update(t)
        t.step()
    assert t.phase == 'wait' and t.supplied == 0
    feed.request = 'lemon'
    feed.update(t)
    assert t.waiting.name == 'lemon'
    assert not t.offer('banana')
    for _ in range(400):
        t.step()
        if t.deliveries:
            break
    assert t.deliveries
    assert not t.offer('lemon')
    for _ in range(250):
        t.step()
    assert t.completed == 1 and not t.deliveries
    assert t.phase == 'wait' and t.width == pytest.approx(.084)
    feed.request = 'lemon'
    feed.count = 2
    first, second = list(c.run(t, feed))
    assert first.name == second.name == 'lemon'
    assert second.placed > first.verified
    assert second.placement != first.placement


def test_extreme_approach_after_another_throw(monkeypatch):
    table = c.Continuous(620000)
    # Reproduce the challenging three-item subsequence of the long run.
    poses = [c.layout.sample(table.rng, c.ppo.NAMES[i % 3], {}) for i in range(168)]
    pending = iter(poses[-3:])
    monkeypatch.setattr(c.layout, 'sample', lambda *args: next(pending))
    rows = list(c.run(table, c.Feeder(c.ppo.NAMES, 3)))
    assert rows[-1].name == 'lemon' and not rows[-1].direct_transfer
    assert rows[-1].status == 'ok' and table.peak < c.fast.MAX_SPEED


def test_guard_fault_is_not_counted_as_success(monkeypatch):
    t = c.Continuous(620000)

    def stop(*args):
        raise c.fast.SpeedLimit

    monkeypatch.setattr(t, 'tick', stop)
    with pytest.raises(c.fast.SpeedLimit):
        list(c.run(t, c.Feeder(c.ppo.NAMES, 1)))
    assert t.completed == t.passed == 0
