"""Offline regression checks for r23 descent and unchanged retry/throw contracts."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.produce_dive23 import phase, policy


def test_motion_scope_and_feedback():
    a = SimpleNamespace(
        retarget=False,
        tip_z=0.162,
        d=SimpleNamespace(qpos=np.zeros(7), qvel=np.ones(7) * 0.2),
        pos=np.arange(7),
        vel=np.arange(7),
        kp=25.0,
        kd=2.0,
    )
    q = np.arange(7) * 0.012
    z = np.full(7, 0.6)
    for name in (
        "approach",
        "transfer",
        "settle",
        "probe",
        "observe",
        "swing",
        "reopen",
    ):
        cmd, gap = policy.correct(a, name, q, 0.071, z)
        np.testing.assert_array_equal(cmd, q)
        assert gap == 0.071
    high, opening = policy.correct(a, "descend", q, 0.071, z)
    assert not np.allclose(high, q) and 0.018 < opening <= 0.084
    a.retarget = True
    cmd, gap = policy.correct(a, "descend", q, 0.071, z)
    np.testing.assert_array_equal(cmd, q)
    assert gap == 0.071
    a.retarget = False
    for h in (0.075, 0.055, 0.025):
        a.tip_z = h
        cmd, gap = policy.correct(a, "close", q, 0.018, z)
        np.testing.assert_array_equal(cmd, q)
        assert gap == 0.018


def test_phase_advances_only_first_descent_observation(monkeypatch):
    a = SimpleNamespace(retarget=False, locked=([-0.41, 0.012, 0.022], 0.15))
    rows = [("descend", i, 0.070) for i in range(23)] + [
        ("close", i, 0.018) for i in range(28)
    ]
    monkeypatch.setattr(phase, "PARENT", lambda *args: iter(rows))
    f = phase.start(None, np.array([0.0] * 6 + [10.0]))
    assert list(f(a, "banana", None)) == rows[9:]
    a.retarget = True
    assert list(f(a, "banana", None)) == rows


def test_model_and_paired_descent():
    from pathlib import Path

    path = Path("outputs/produce_dive23/r23.npz")
    if not path.exists():
        pytest.skip("requires trained r23 and local recorded clocks")
    from scripts.produce_coast22.separation import test_cases as cases
    from scripts.produce_dive23 import bench as d

    with np.load(path) as cp:
        assert cp["offline_only"] and cp["hz"] == 200
        w = cp["w"]
        assert cp["parent"] == sha256((d.b.OUT / "r22.npz").read_bytes()).hexdigest()
        assert w.shape == policy.SHAPE and np.isfinite(w).all()
    d.b.init("holdout")
    samples = cases()
    try:
        for i in (150, 97, 410):
            task = samples[i]
            a = d.b.s.smooth.actor
            old = d.run((task, None, None, d.COAST))
            initial = np.array(a.applied)[
                : 2 * [x[0] for x in a.history].index("descend")
            ]
            new = d.run((task, w, None, d.COAST))
            assert old["ok"] and new["ok"] and new["retries"] == 0
            assert old["timing"]["reach"] == new["timing"]["reach"]
            assert new["timing"]["down"] < old["timing"]["down"]
            assert new["post"]["endq"] < 0.1
            assert not new["hard"] and not new["bridge_rejects"]
            assert new["speed"] < 1 and new["torque"] < 1 and new["guard"] < 1
            np.testing.assert_array_equal(
                initial, np.asarray(a.applied)[: len(initial)]
            )
    finally:
        d.b.s.bench.base.init()
