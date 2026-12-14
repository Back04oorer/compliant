from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('mujoco')
from sim.piper_fast_grasp.timed_eval import timings


@pytest.mark.parametrize(('start_ms','drift','table','passed'), [
    (950, 0., False, True), (1000, 0., False, False),
    (950, .004, False, False), (950, 0., True, False)])
def test_full_second_stationary_before_deadline(start_ms, drift, table, passed):
    samples = []
    for ms in range(1, 2001):
        t = ms/1000.
        center = np.array([drift*t, 0., .25])
        samples.append((t, ms >= start_ms, center, np.zeros(3)))
    env = SimpleNamespace(samples=samples, start_z=.02, lift_target=.20, table_touch=table,
                          model=SimpleNamespace(opt=SimpleNamespace(timestep=.001)))
    row = timings(env)
    assert row['first_20cm_s'] == start_ms/1000
    assert row['passed'] == passed
    if drift:
        assert row['contact_hold_s'] and row['stationary_finish_s'] is None
