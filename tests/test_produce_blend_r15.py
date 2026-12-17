"""Simulation only. No camera, follower, TUI or CAN dependencies."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
from scripts.produce_blend import bench
from scripts.produce_blend import policy as p
from scripts.produce_blend.audit import compare


def test_glide_motion_metrics():
    t = np.arange(100) / 100
    x = np.column_stack((0 * t, t, 0 * t))
    tags = ["approach"] * 45 + ["descend"] * 23 + ["close"] * 32
    v = bench.elapsed(tags, t, x)
    assert v["hang"] == 0 and v["entry"] == pytest.approx(1.0)
    assert v["notch"] < 1.0e-8
    x[:, 1] = np.maximum(0.0, t - 0.52) + np.minimum(t, 0.4)
    v = bench.elapsed(tags, t, x)
    assert v["hang"] > 0.07 and v["entry"] < 1.0e-8 and v["notch"] > 0.9


def test_vector_reversal_despite_even_speed():
    t = np.arange(100) / 100
    tags = ["probe"] * 11 + ["swing"] * 89
    x = np.column_stack((t + np.maximum(0, t - 0.6) ** 2, 0 * t, 0 * t))
    q = np.zeros((len(t), 7))
    before = bench.stroke(tags, t, x, q)
    x[:40, 0] = 0.4 - t[:40]
    x[40:, 0] -= 0.4
    q[:, 6] = np.abs(t - 0.5)
    after = bench.stroke(tags, t, x, q)
    assert before["lateral"] == 0.0
    assert after["lateral"] > 0.35 and after["turn"] > before["turn"]
    assert after["wrist"] > 0.3


def test_same_selection_for_online_and_batch():
    rng = np.random.default_rng(14017)
    w = rng.normal(size=(9, p.OPTIONS + p.RELEASE)).astype("f")
    x = rng.normal(size=(50, 9)).astype("f")
    out = p.project(x, w)
    assert out.shape == (50, p.FULL + p.STROKE + 1 + p.RELEASE)
    np.testing.assert_allclose(out, [p.project(row, w) for row in x], atol=1.0e-5)
    np.testing.assert_allclose(
        out[:, : -p.RELEASE], p.project(x, w[:, : p.OPTIONS]), atol=1.0e-5
    )


def test_physics_report_rejects_mismatched_cases():
    with pytest.raises(ValueError, match="unpaired"):
        compare([{"seed": 4, "name": "banana"}], [{"seed": 5, "name": "banana"}])


@pytest.mark.skipif(
    not (p.OUT / "r15c.npz").exists() or not bench.prev.old.BAG.exists(),
    reason="local training inputs",
)
def test_lemon_update_only_changes_release_head_and_freezes_other_classes():
    old = p.load(p.OUT / "r15b.npz")
    new = p.load(p.OUT / "r15c.npz")
    x = bench.inputs(bench.suite("latest"))
    a, b = p.project(x, old), p.project(x, new)
    np.testing.assert_array_equal(a[x[:, -1] == 0], b[x[:, -1] == 0])
    np.testing.assert_array_equal(a[:, : -p.RELEASE], b[:, : -p.RELEASE])
    assert np.any(a != b)


@pytest.mark.skipif(not p.BASE.exists(), reason="local r14c")
def test_reject_nonfinite_and_changed_parent(tmp_path):
    path = tmp_path / "bad.npz"
    with np.load(p.BASE) as file:
        src = dict(file)
    w = np.zeros((9, p.OPTIONS + p.RELEASE), np.float32)
    w[1, 2] = np.nan
    np.savez(path, blend=w, **src)
    with pytest.raises(ValueError, match="invalid coordination"):
        p.load(path)
    src["sweep"][0, 0] += 1
    np.savez(path, blend=np.nan_to_num(w), **src)
    with pytest.raises(ValueError, match="changed base"):
        p.load(path)


@pytest.mark.skipif(
    not (p.OUT / "r15c.npz").exists() or not bench.prev.old.BAG.exists(),
    reason="local training inputs",
)
def test_replay_both_options_and_reuse():
    w = p.load(p.OUT / "r15c.npz")
    jobs = bench.suite("latest")
    x = bench.inputs(jobs)
    z = p.project(x, w)
    use = z[:, p.FULL + p.STROKE] > 0
    assert np.any(use) and not np.all(use)
    a, b = int(np.flatnonzero(use)[0]), int(np.flatnonzero(~use)[0])
    idx = [a, b, a]
    with bench.pool(1) as ex:
        rows = bench.batch(
            ex, [jobs[i] for i in idx], (x @ p.check_base())[idx], z[idx]
        )
    assert rows[0] == rows[-1]
    for row in rows:
        assert row["ok"] and not row["fault"]
        assert max(row["speed"], row["guard"], row["torque"]) < 1
