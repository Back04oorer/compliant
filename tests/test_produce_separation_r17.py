"""Offline only. Contact semantics and matched replay of loaded swing policies."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
from scripts.produce_separation import audit, bench
from scripts.produce_separation import policy as p
from scripts.produce_separation.trace import Trace
from scripts.produce_side.bench import FINGERS


def event(gap):
    actor = SimpleNamespace(flow_samples=[(0.084,)])
    d = SimpleNamespace(
        body=lambda name: SimpleNamespace(xipos=[0.0, 0.0, 0.10]), contact=[]
    )
    table = SimpleNamespace(d=d)
    tracer = Trace(actor)
    tracer.initial_z = 0.03
    tracer.sample(table, "banana", FINGERS)
    for _ in range(gap):
        tracer.sample(table, "banana", set())
    tracer.sample(table, "banana", {"gripper_link1"})
    return tracer


def test_inherited_one_millisecond_contact_definition():
    early = event(4)
    assert early.hit is None and early.release is None and early.rebound == 1
    hit = event(5)
    assert hit.hit - hit.release == 5 and hit.rebound == 0
    assert hit.metrics()["contact_ms"] == 1 and hit.metrics()["fingers"] == [
        ["gripper_link1"]
    ]
    assert hit.metrics()["open_ms"] == 0
    assert event(51).hit == 52


def test_changed_pickups_cannot_be_compared():
    trial = {
        "name": "banana",
        "mode": "shift",
        "seed": 33,
        "tests": [],
        "recoveries": [],
        "locks": [],
    }
    with pytest.raises(ValueError, match="unmatched"):
        audit.compare([trial], [{**trial, "seed": 34}], "new")
    with pytest.raises(ValueError, match="pickup"):
        audit.compare([trial], [{**trial, "tests": [{"held": True}]}], "new")


@pytest.mark.skipif(not p.BASE.exists(), reason="r16d local snapshot")
def test_pin_and_dimension_checks(tmp_path):
    path = tmp_path / "r.npz"
    mat = np.zeros((p.OBS, p.DIM), np.float32)
    p.save(path, mat)
    np.testing.assert_array_equal(p.load(path), mat)
    with np.load(path) as f:
        layers = dict(f)
    layers["separation"][0, 0] = np.inf
    np.savez(path, **layers)
    with pytest.raises(ValueError, match="invalid release"):
        p.load(path)
    layers["separation"][0, 0] = 0
    layers["recover"][0, 1] += 0.1
    np.savez(path, **layers)
    with pytest.raises(ValueError, match="r16d layers"):
        p.load(path)


@pytest.mark.skipif(not (p.OUT / "r17c.npz").exists(), reason="local training run")
def test_dispatch_and_parent(tmp_path):
    w = p.load(p.OUT / "r17c.npz")
    assert w.shape == (3, p.OBS, p.DIM + p.PRE)
    for i, name in enumerate(p.NAMES):
        src = p.load(p.OUT / (bench.read("selection")[name] + ".npz"))
        np.testing.assert_array_equal(w[i, :, : src.shape[1]], src)
    w[1, 11, p.DIM] = 1
    path = tmp_path / "r.npz"
    p.save(path, w)
    with pytest.raises(ValueError, match="earlier"):
        p.load(path)


@pytest.mark.skipif(
    not (p.OUT / "r17c.npz").exists() or not bench.prior.b.prev.old.BAG.exists(),
    reason="local training run",
)
def test_reused_worker_preserves_decisions_and_timing():
    items = bench.suite("test")
    tasks = [items[j] for j in (2572, 557, 1869, 2572)]
    with bench.pool(1) as ex:
        a = bench.batch(ex, tasks)
        b = bench.batch(ex, tasks, weights=p.load(p.OUT / "r17c.npz"))
        retry = bench.suite("retry")
        lost = bench.batch(ex, retry[-1:], weights=p.load(p.OUT / "r17c.npz"))[0]
    assert lost["status"] == "no_target" and lost["open_ms"] is None
    assert lost["release_ms"] is None and lost["hit_ms"] is None
    for group in (a, b):
        x, y = group[0].copy(), group[-1].copy()
        for key in ("context", "before"):
            np.testing.assert_equal(x.pop(key), y.pop(key))
        np.testing.assert_equal(x, y)
    for x, y in zip(a, b, strict=True):
        assert x["recontact"] and x["hit_ms"] >= x["release_ms"] + 5
        assert y["recontact"] == int(y["hit_ms"] is not None)
        assert x["tests"] == y["tests"] and x["recoveries"] == y["recoveries"]
        assert x["locks"] == y["locks"]
        assert max(y["guard"], y["torque"], y["speed"]) < 1


@pytest.mark.skipif(
    not (p.OUT / "r17c.npz").exists() or not bench.prior.b.prev.old.BAG.exists(),
    reason="local training run",
)
def test_geometric_reward_never_changes_contact_or_first_throw(tmp_path):
    w = p.load(p.OUT / "r17c.npz")
    combined = np.pad(w, ((0, 0), (0, 0), (0, p.SPAN)))
    path = tmp_path / "extra.npz"
    p.save(path, combined)
    np.testing.assert_array_equal(p.load(path), combined)
    tests = bench.suite("test")
    rows = bench.read("test_r17c")
    i = next(i for i, r in enumerate(rows) if r["ok"] and not r["recoveries"])
    with bench.pool(1) as ex:
        r = bench.batch(ex, [tests[557]], weights=w)[0]
        s = bench.batch(ex, [tests[557]], weights=combined, record="clearance")[0]
        combined[:, 0, -p.SPAN :] = 0.5
        normal = bench.batch(ex, [tests[i]], weights=combined)[0]
    assert s["clearance"][1] < 0 < s["clearance"][-1]
    for key in ("release_ms", "hit_ms", "contact_ms", "impulse", "distance"):
        assert r[key] == s[key]
        assert normal[key] == rows[i][key]
    combined[0, 0, 0] += 0.1
    p.save(path, combined)
    with pytest.raises(ValueError, match="r17c prefix"):
        p.load(path)
