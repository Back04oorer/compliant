"""Offline tests for the PPO-only post-release change. No device imports."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.produce_coast22.policy import SHAPE, Coast


@pytest.fixture(scope="module")
def candidate():
    path = Path("outputs/produce_center24/r24.npz")
    if not path.exists():
        pytest.skip("requires local trained weights and recorded clocks")
    from scripts.produce_center24 import bench as b

    with np.load(path) as cp:
        params = dict(cp)
    return b, params


def test_only_coast_weights_changed(candidate):
    b, cp = candidate
    old = b.d.b.OUT / "r22.npz"
    with np.load(old) as original:
        for name in original.files:
            if name != "w":
                np.testing.assert_array_equal(cp[name], original[name])
    assert cp["hz"] == 200 and cp["delayed"] and cp["offline_only"]
    assert cp["coast_sha"] == sha256(old.read_bytes()).hexdigest()
    assert cp["dive_sha"] == sha256((b.d.OUT / "r23.npz").read_bytes()).hexdigest()
    assert cp["w"].shape == SHAPE and np.isfinite(cp["w"]).all()
    assert not np.array_equal(cp["w"], b.BASE)


def test_training_geometry_and_travel(candidate):
    b, _ = candidate
    assert abs(b.CENTER[0] + 0.403) < 0.005 and abs(b.CENTER[1]) < 0.005
    assert len(b.GRID) > 900
    assert b.length([[0, 0, 0], [0, 0, 1], [0, 1, 1]]) == pytest.approx(2.0)
    eye, vec, limit = b.rays()
    np.testing.assert_allclose(eye + vec.reshape(-1, 3) * limit[:, None], b.GRID)


def test_matched_launch_and_no_future_input(candidate, monkeypatch):
    b, cp = candidate
    b.d.b.init("holdout")
    tasks = b.pairs(600, 780125, 342000000)
    actor = b.d.b.s.smooth.actor
    apply = Coast.apply

    def observe(head, arm, state, cmd, mid):
        if cmd is None:
            return apply(head, arm, state, cmd, mid)
        jaw = arm.last_cmd[7]
        apply(head, arm, state, cmd, mid)
        assert arm.last_cmd[7] == jaw

    monkeypatch.setattr(Coast, "apply", observe)
    try:
        first = tasks[0][0]
        old = b.trial((first, b.BASE, None))
        commands = np.array(actor.applied)
        new = b.trial((first, cp["w"], None))
        actual = np.array(actor.applied)
        assert old["ok"] and new["ok"] and not new["hard"]
        assert old["timing"] == new["timing"]
        assert len(commands) == len(actual)
        np.testing.assert_array_equal(commands[:-97], actual[:-97])
        # Jaw feedback can differ after the joint motion diverges. Check the
        # residual itself leaves the jaw intact on every tick (observe above).
        assert not np.array_equal(commands[:, :7], actual[:, :7])
        assert new["post"]["mount_gap"] > 0 and new["post"]["table_gap"] > 0
        for nxt in (tasks[0][1], tasks[1][1]):
            r, q = b.trial(([first, nxt], cp["w"], None))
            np.testing.assert_array_equal(r["post"]["stop"], new["post"]["stop"])
            assert q["seed"] == nxt[0][0] and q["start"] == 1
    finally:
        b.d.b.s.bench.base.init()
