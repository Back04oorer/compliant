"""Offline retry accounting, actuator timing, unchanged r15c and re-lock."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
from scripts.produce_retry import bench, policy
from scripts.produce_retry.audit import paired
from scripts.produce_retry.metrics import camera, line
from sim.piper_fast_grasp.produce_recovery import OPEN, SWING


def test_event_boundaries_follow_open_not_the_first_reacquisition():
    phases = [
        "probe",
        "reopen",
        "observe",
        "descend",
        "close",
        "probe",
        "observe",
        "close",
        "probe",
    ]
    a = SimpleNamespace(
        history=[(p, None) for p in phases],
        flow_samples=[(i * 0.01, [0.2, 0.2, 0.01 * i]) for i in range(len(phases))],
    )
    raw = {
        "probes": [
            (2, 0.01, OPEN, False),
            (7, 0.02, OPEN, False),
            (10, 0.03, SWING, True),
        ],
        "carried": [(0, 0, False), (1, 0.008, False), (2, 0.03, True)],
    }
    tests, events = bench.events(a, raw)
    assert [e["held"] for e in events] == [False, True]
    assert [e["until_probe"] for e in events] == [5, 8]
    assert events[0]["motion"]["seconds"] == pytest.approx(0.04)
    assert tests[-1]["held"] and tests[-1]["contacts"] == 2


def test_stationary_time_uses_observation_clock():
    t = np.arange(110) * 0.01
    x = np.zeros((len(t), 3))
    x[:, 2] = np.clip(t - 0.30, 0, 0.1)
    v = bench.measure(x, t, ["observe"] * len(t), 0, len(t) - 1)
    assert v["seconds"] == pytest.approx(1.09)
    assert v["up"] == pytest.approx(0.10)
    assert 0.89 < v["still"] < 1.0
    assert v["path"] == pytest.approx(0.10)


def test_counts_never_hide_failed_relock_and_do_not_mix_absence(monkeypatch):
    monkeypatch.setattr(bench.b, "stats", lambda rows: {})

    def row(status, held, ok=0, mode="moved"):
        return {
            "mode": mode,
            "status": status,
            "ok": ok,
            "tests": [{"held": False}],
            "recoveries": [{"held": v, "motion": None} for v in held],
            "retry": 0,
            "locks": [],
            "gave_up": 0,
            "fault": "",
        }

    a = row("swing", [False, True], 1)
    b = row("no_target", [False])
    c = row("release", [True])
    hidden = row("no_target", [False], mode="absent")
    d = bench.summary([a, b, c, hidden])
    assert d["retry_cases"] == 3 and d["retry_attempts"] == 4
    assert d["first_retry_held_rate"] == pytest.approx(1 / 3)
    assert d["retry_held_rate"] == pytest.approx(2 / 3)
    assert d["retry_ok_rate"] == pytest.approx(1 / 3)
    assert d["retry_attempt_held_rate"] == 0.5
    assert "2/3" in line(d)
    empty = bench.summary([hidden])
    assert empty["retry_held_rate"] is None and empty["lost"] == 1


def test_camera_counts_episodes_across_simulation_restarts():
    r = camera(
        [
            {"status": "swing", "opens": 2, "success": True, "fresh_locks": 2},
            {"status": "no_target", "opens": 1, "fresh_locks": 0},
            {"status": "timeout"},
            {"status": "swing", "success": True, "opens": 0},
        ]
    )
    assert r["retry_attempts"] == 3 and r["retry_cases"] == 2
    assert r["retry_ok_rate"] == 0.5 and r["ok"] == 2 and r["timeouts"] == 1


def test_reject_unmatched_first_attempts():
    row = {"seed": 3, "name": "banana", "mode": "shift", "tests": [{"held": False}]}
    with pytest.raises(ValueError, match="first attempt"):
        paired([row], [{**row, "tests": []}], "new")


@pytest.mark.skipif(not policy.BASE.exists(), reason="local r15c")
def test_weights_require_exact_parent(tmp_path):
    f = tmp_path / "trial.npz"
    w = np.zeros((9, policy.DIM))
    policy.save(f, w)
    np.testing.assert_equal(policy.load(f), w)
    with np.load(f) as data:
        inputs = dict(data)
    inputs["recover"][1, 0] = np.nan
    np.savez(f, **inputs)
    with pytest.raises(ValueError, match="invalid recovery"):
        policy.load(f)
    inputs["blend"][0, 0] += 1
    np.savez(f, **inputs)
    with pytest.raises(ValueError, match="weights changed"):
        policy.load(f)


@pytest.mark.skipif(
    not (policy.OUT / "r16c.npz").exists() or not bench.b.prev.old.BAG.exists(),
    reason="local training artifacts",
)
def test_real_physics_and_reused_actor():
    jobs = bench.suite("retry")
    x, p, z = bench.actions(jobs)
    with bench.pool(1) as ex:
        idx = [0, 120, 181, 0]
        selected = [jobs[i] for i in idx]
        base = bench.batch(ex, selected, p[idx], z[idx])
        for name in ("r16c", "r16d", "r16e"):
            f = policy.OUT / f"{name}.npz"
            if not f.exists():
                continue
            v = bench.batch(ex, selected, p[idx], z[idx], (x @ policy.load(f))[idx])
            assert v[0] == v[-1]
            assert [r["tests"][0] for r in v] == [r["tests"][0] for r in base]
            assert (
                v[0]["recoveries"][0]["motion"]["seconds"]
                < base[0]["recoveries"][0]["motion"]["seconds"]
            )
            assert (
                v[0]["recoveries"][0]["motion"]["up"]
                < base[0]["recoveries"][0]["motion"]["up"]
            )
            assert v[1]["retry"] >= 2 and len(v[1]["tests"]) >= 3
            assert v[2]["status"] == "no_target" and not v[2]["locks"]
            assert all(max(r["speed"], r["torque"], r["guard"]) < 1 for r in v)
