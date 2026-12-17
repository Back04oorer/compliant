"""Check the dual clock, jaw latency and sensor use without a robot."""

import numpy as np
import pytest

from scripts.produce_rate import bench


@pytest.fixture(scope="module")
def setup():
    bench.init()
    yield bench.base.base.b.prior.legacy.actor
    bench.base.init()


def test_reference_holds_for_two_samples(setup):
    task = bench.base.cases(600, 133061, 202500000, 0.15)[0]
    r = bench.run((task, None))
    assert r["ok"] and len(setup.applied) == 2 * len(setup.history)
    np.testing.assert_array_equal(setup.applied[::2], setup.applied[1::2])
    np.testing.assert_allclose(
        np.diff([t for t, *_ in setup.flow_samples]), 0.01, atol=1e-8
    )


def test_fresh_feedback_between_policy_ticks(setup, monkeypatch):
    task = bench.base.cases(600, 133061, 202500000, 0.15)[0]
    calls = []
    original = setup.refresh

    def refresh(state, phase, gap):
        prev = (setup.ticks, setup.age17, setup.down19, setup.d.qpos.copy())
        result = original(state, phase, gap)
        np.testing.assert_array_equal(setup.inner_data.qpos[setup.pos], state.q)
        np.testing.assert_array_equal(setup.d.qpos, prev[-1])
        assert (setup.ticks, setup.age17, setup.down19) == prev[:3]
        calls.append(setup.sample_stamp)
        return result

    monkeypatch.setattr(setup, "refresh", refresh)
    result = bench.run((task, bench.CONFIG["split"]))
    assert result["ok"] and len(calls) * 2 == len(setup.applied) == 2 * len(
        setup.history
    )
    assert max(result[k] for k in ("guard", "speed", "torque")) < 1
    primary = np.array([t for t, *_ in setup.flow_samples])
    np.testing.assert_allclose(calls, primary + 0.005, atol=1e-8)
    cmd = np.array(setup.applied)
    assert np.max(abs(np.diff(cmd[:, 7]))) <= 0.00080001
    assert np.any(abs(cmd[1::2, :7] - cmd[::2, :7]) > 1e-4)


def test_retry_and_empty_zone(setup):
    tasks = bench.base.shifted(122121, 203500000, 2)
    ret = bench.run((tasks[0], bench.CONFIG["split"]))
    assert ret["retries"] == 1 and ret["ok"]
    absent = bench.run((tasks[-1], bench.CONFIG["split"]))
    assert absent["mode"] == "absent" and absent["status"] == "no_target"
    assert all(phase != "swing" for phase, _ in setup.history)


def test_jitter_keeps_outer_period(setup):
    task = bench.base.cases(600, 133061, 202500000, 0.15)[0]
    r = bench.run((task, bench.CONFIG["split"], True))
    assert r["jerk5"] is None
    np.testing.assert_allclose(
        np.diff([v[0] for v in setup.flow_samples]), 0.010, atol=1e-8
    )
    assert set(np.round(np.diff([v[0] for v in setup.servo_samples]) * 1000)) == {
        4.0,
        5.0,
        6.0,
    }
