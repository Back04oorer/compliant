"""Offline invariants for the learned coast response, clocks and motion metrics."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.produce_coast22 import bench, policy
from scripts.produce_coast22.measure import DT, OUT, motion


@pytest.mark.skipif(not (OUT / "r22.npz").exists(), reason="requires offline export")
def test_export_reproduces_delayed_policy():
    with np.load(OUT / "r22.npz") as model, np.load(OUT / "selected.npz") as source:
        assert model["hz"] == 200 and model["offline_only"] and model["delayed"]
        parent = (bench.s.OUT / "selected.npz").read_bytes()
        assert model["parent"] == sha256(parent).hexdigest()
        np.testing.assert_array_equal(model["w"], source["w"])
        np.testing.assert_array_equal(model["filter_mask"], policy.MASK)
        np.testing.assert_array_equal(
            model["apply_mask"], policy.MASK * policy.SEPARATE
        )
        np.testing.assert_array_equal(model["basis"], policy.BASIS)


def test_switch_uses_only_open_swing_and_keeps_jaw():
    a = SimpleNamespace(
        last_cmd=np.r_[np.full(7, 0.04), 0.08],
        kp=np.full(7, 10.0),
        kd=np.ones(7),
        locked=([-0.42, -0.06, 0.025], 0.25),
        fruit17="banana",
        d="full",
        inner_data="mid",
    )
    state = SimpleNamespace(q=np.zeros(7), qd=np.ones(7) * 0.19)
    raw = a.last_cmd.copy()
    net = policy.Coast(np.ones(policy.SHAPE))
    for cmd in (
        None,
        ("observe", None, 0.084),
        ("probe", None, 0.084),
        ("swing", None, 0.018),
    ):
        net.apply(a, state, cmd, False)
    assert net.i == 0
    np.testing.assert_array_equal(a.last_cmd, raw)
    assert np.all(policy.MASK[:16] == 0) and np.all(policy.MASK[109:] == 0)
    assert net.filtered is None
    delayed = policy.Coast(np.ones(policy.SHAPE), delayed=True)
    for i in range(25):
        delayed.apply(a, state, ("swing", None, 0.084), i % 2 == 1)
        np.testing.assert_array_equal(a.last_cmd, raw)
    assert delayed.filtered is not None and policy.SEPARATE[25] > 0


def test_low_speed_counts_only_turn():
    t = np.arange(123) * DT
    p = np.column_stack([0.28 * t, 0.25 * (t - 0.30) ** 2, np.zeros_like(t)])
    q = np.zeros((len(t), 7))
    moving = motion(t, p, q)
    assert moving["time_turn"] == pytest.approx(0.30) and moving[
        "dip"
    ] == pytest.approx(0.28)
    assert moving["slow"] == 0
    p[:, 0] = 0
    slow = motion(t, p, q)
    assert slow["dip"] < 1e-8 and slow["slow"] > 0.2


@pytest.mark.skipif(
    not (OUT / "selected.npz").exists(),
    reason="requires trained weights and local clocks",
)
def test_paired_mujoco_keeps_grasp_and_opening_timing():
    bench.init("holdout")
    a = bench.s.smooth.actor
    try:
        task = bench.prepare(bench.sample(1, 1428, 270000000))[0]
        with np.load(OUT / "selected.npz") as cp:
            w = cp["w"]
        assert w.shape == policy.SHAPE and np.isfinite(w).all()
        old = bench.run((task, None, None))
        before = np.asarray(a.applied).copy()
        cur = bench.run((task, (w, True), None))
        after = np.asarray(a.applied)
        assert old["post"] is not None and cur["post"] is not None
        assert not old["hard"] and not cur["hard"]
        assert before.shape == after.shape
        np.testing.assert_allclose(after[:-97], before[:-97], atol=1.0e-6)
        assert np.max(abs(after[-97:, :7] - before[-97:, :7])) > 0.01
        assert cur["total"] == old["total"]
        assert cur["post"]["endq"] < 0.1
        assert cur["post"]["brake"] < old["post"]["brake"]
    finally:
        bench.s.bench.base.init()
