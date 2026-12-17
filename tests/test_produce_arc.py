from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp import produce_arc as arc


def test_sustained_separation_then_recontact(monkeypatch):
    monkeypatch.setattr(arc.direct.StepMonitor, 'sample', lambda *args: None)
    touched = set()
    t = SimpleNamespace(target='banana', contacts=lambda *a, **kw: (touched, None))
    monitor = arc.FlightCheck()
    monitor.active = True
    for _ in range(2):
        monitor.sample(t, None)
    touched.update(arc.toss.FINGERS)
    monitor.sample(t, None)
    assert not monitor.recontact
    touched.clear()
    for _ in range(7):
        monitor.sample(t, None)
    touched.update(arc.toss.FINGERS)
    monitor.sample(t, None)
    assert monitor.recontact


@pytest.mark.skipif(not arc.BASE.exists() or not (arc.OUT/'selected.npz').exists(),
                    reason='Local produce policies required')
@pytest.mark.parametrize('name', arc.ppo.NAMES)
def test_actual_free_flight_without_planner(name, monkeypatch):
    def forbidden(*args, **kw):
        pytest.fail('planning or IK called')
    for key in ('plan', 'transit', 'handoff', 'solve', 'overhead', 'move'):
        monkeypatch.setattr(arc.Arc, key, forbidden)
    t = arc.Arc()
    head = np.load(arc.OUT/'selected.npz')['head']
    baseline, _, _ = t.trial(name, 510000, np.zeros_like(head))
    row, _, _ = t.trial(name, 510000, head)
    assert row['placement'] == baseline['placement']
    assert baseline['rise_m'] < .01 and not baseline['arc']
    assert row['arc'] and row['status'] == 'ok'
    assert row['rise_m'] >= .05 and row['flight'] >= .25 and row['vz'] > 0
    assert row['peak'] <= arc.fast.MAX_SPEED and not t.monitor.recontact
    assert t.landed and arc.toss.contained(*t.bounds(name))
    assert np.isclose(row['rise_m'], np.max(np.array(t.path)[:, 2])-t.path[0][2])
    for other in set(arc.ppo.NAMES)-{name}:
        assert t.d.body(other).xpos[0] > 2.
