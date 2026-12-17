"""Offline PPO and encoder-link regression checks."""

from pathlib import Path

import numpy as np
import pytest

from scripts.produce_hz200 import audit, bench, records
from scripts.produce_hz200.compare import good
from scripts.produce_hz200.link import Link
from scripts.produce_hz200.policy import AXES


def test_causal_samples_and_hold():
    # Irregular age forces duplicate samples and a stale frame.
    db = (
        {"kd": [1] * 7, "calibration_delays": [[7, 2]]},
        [np.array([[10, 12, 0], [10, 27, 5], [10, 7, 1]])],
    )
    for profile in ("fixed", "paced", "legacy"):
        link = Link(db, 13, profile)
        at = np.r_[0, np.cumsum(link.dt[:-1])]
        assert link.dt.min() > 0
        assert np.all(link.age > 0) and np.all(link.bridge_age >= 0)
        assert np.all(np.diff(at - link.age) >= 0)
        assert np.any(np.diff(at - link.age) == 0)
        assert np.all(np.diff(at - link.bridge_age) >= 0)
    link = Link(db, 13, "fixed")
    link.k = 80
    link.traj = np.full((130, 9), np.nan)
    link.control = np.full_like(link.traj, np.nan)
    link.enable(np.zeros(8))
    q, v, w = link.read()
    assert np.all(q == 0) and np.all(v == 0) and w == 0
    for j in (1, 2, 3):
        link.send(np.r_[np.full(7, j), j * 0.01])
        link.k += 5
    assert np.isfinite(link.control[80:95]).all()
    np.testing.assert_array_equal(link.control[80:87, :7], 0)
    np.testing.assert_array_equal(link.control[87:92, :7], 1)
    np.testing.assert_allclose(
        link.control[82:87, 7:], np.tile([0.005, -0.005], (5, 1))
    )


@pytest.mark.skipif(
    not all((Path("outputs") / p).exists() for p, _ in records.BAGS.values()),
    reason="requires the pinned local MCAP recordings",
)
def test_calibration_excludes_latest_nine_runs():
    trials = list(records.logs())
    assert len(trials) == 37 and sum(len(a.ack) for a in trials) == 8868
    assert [i for i, a in enumerate(trials) if a.fit] == list(range(28))
    assert all(np.all(a.ack >= a.sensor) for a in trials)
    if (records.OUT / "clocks.npz").exists():
        with np.load(records.OUT / "clocks.npz") as clocks:
            assert list(clocks) == [str(i) for i in range(28)]
            for i, a in enumerate(trials[:28]):
                np.testing.assert_allclose(clocks[str(i)][:, 0], np.diff(a.ack))


@pytest.fixture(scope="module")
def actor():
    if not (records.OUT / "selected.npz").exists():
        pytest.skip("requires the local r20 checkpoint")
    bench.init()
    yield bench.base.base.b.prior.legacy.actor
    bench.base.init()


def test_five_ms_ppo_actions(actor):
    net = audit.weights("selected")
    task = bench.base.cases(480, 114679, 231000000, 0.15)[36]
    row = bench.run((task, net, "fixed"))
    assert good(row) and row["jaw_step"] <= 0.00080001
    assert len(actor.applied) == 2 * len(actor.history) == actor.plant.index
    assert row == bench.run((task, net, "fixed"))
    row, x, action, mu, cmd, *_ = bench.run((task, net, "fixed", 2456, 0.06))
    assert x.shape == (row["n"], 8, 16)
    assert action.shape == mu.shape == cmd.shape == (row["n"], 8)
    np.testing.assert_allclose(np.einsum("nij,ij->ni", x, net[1][AXES]), mu, atol=2e-6)
    np.testing.assert_array_equal(np.diff([s[0] for s in actor.actual_samples]), 5)
    with pytest.raises(RuntimeError, match="offline only"):
        actor.execute()


def test_ppo_retry_and_empty_zone(actor):
    tasks = bench.base.shifted(7112, 216500000, 2)
    net = audit.weights("selected")
    retry = bench.run((tasks[14], net, "mix"))
    assert good(retry) and retry["retries"] == 1
    assert not good(dict(retry, bridge_rejects=1))
    absent = bench.run((tasks[-1], net, "mix"))
    assert absent["mode"] == "absent" and absent["status"] == "no_target"
    assert all(phase != "swing" for phase, _ in actor.history)
