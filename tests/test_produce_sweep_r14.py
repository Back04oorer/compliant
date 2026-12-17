"""R14 offline checks. The in-process dummy never sends a robot command."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.produce_sweep import bench
from scripts.produce_sweep.evaluate import compare
from scripts.produce_sweep.policy import (
    BASE,
    CLOSING,
    DIM,
    LIFT,
    OUT,
    PRESS,
    Sweep,
    load,
)


class Parent:
    def begin(self, *args):
        self.policy = SimpleNamespace(weights={"b2": np.zeros(6)})
        self.seen = []

    def features(self, *args):
        return np.ones(30)

    def choose(self, *args):
        self.seen.append(self.policy.weights["b2"][LIFT])
        return PRESS

    def motion_steps(self, name):
        yield "transfer", None, 0.071
        for _ in range(23):
            yield "descend", None, 0.071
        yield "close", None, 0.018
        self.choose(name, CLOSING)
        for _ in range(9):
            yield "close", None, 0.018
        yield "reopen", None, 0.084

    def pd_target(self, phase, q, gap):
        return q

    def test_lift(self, name):
        yield "probe", None, 0.018


class Dummy(Sweep, Parent):
    def __init__(self, option):
        self.sweep_action = None if option is None else np.r_[np.full(DIM, 0.3), option]
        self.begin(None, None)
        self.kd = self.kp = np.ones(7)
        self.pos = self.vel = np.arange(7)
        self.prev_drive = np.zeros(7)
        self.d = SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7))


def test_grip_is_an_actor_choice_and_keeps_reopen():
    short, base, slow = [list(Dummy(q).motion_steps("banana")) for q in (1, None, -1)]
    assert base == slow
    assert len(short) == len(base) - 7
    assert short[-1] == base[-1] and short[0] == base[0]
    assert all(0.018 < g <= 0.071 for p, _, g in short if p == "descend")
    assert short[23][2] < base[23][2]
    assert [g for p, _, g in short if p == "close"] == [0.018] * 3


def test_lift_logit_is_local_to_the_closing_decision():
    a = Dummy(1)
    a.choose("banana", CLOSING)
    a.choose("banana", 1)
    assert a.seen[0] > 0 and a.seen[1] == 0
    assert not a.policy.weights["b2"].any()


def test_feedback_changes_all_seven_channels_without_touching_recovery():
    a, b = Dummy(1), Dummy(-1)
    q = np.ones(7)
    for actor in (a, b):
        list(actor.test_lift("banana"))
        assert actor.open14 == actor.age14 == 0
        np.testing.assert_array_equal(actor.pd_target("reopen", q, 0.084), q)
    assert np.all(a.pd_target("probe", q, 0.018) != q)
    np.testing.assert_array_equal(b.pd_target("probe", q, 0.018), q)
    np.testing.assert_allclose(
        a.pd_target("swing", q, 0.018), b.pd_target("swing", q, 0.018)
    )
    a.pd_target("swing", q, 0.084)
    assert a.open14 == 1
    list(a.test_lift("banana"))
    assert a.open14 == a.age14 == 0


def test_pre_peak_drop_excludes_deceleration_after_peak():
    t = np.arange(130) * 0.01
    p = ["close"] * 20 + ["probe"] * 10 + ["swing"] * 100
    xyz = np.zeros((len(t), 3))
    xyz[:, 1] = np.interp(
        t, [0, 0.30, 0.45, 0.60, 0.80, 1.1], [0, 0, 0.1, 0.1, -0.35, -0.35]
    )
    out = bench.motion(p, t, xyz, t * 0)
    assert out["back"] == pytest.approx(0.10)
    assert out["close"] == pytest.approx(0.2)
    assert out["fraction"] == pytest.approx(1)
    xyz[:, 1] = -(np.clip(t - 0.32, 0, 0.4) ** 2)
    out = bench.motion(p, t, xyz, t * 0)
    assert out["back"] == 0 and out["drop"] < 1e-8


def test_seed_mismatch():
    with pytest.raises(ValueError, match="unpaired"):
        compare([{"seed": 1}], [{"seed": 2}])


@pytest.mark.skipif(not BASE.exists(), reason="local R13")
def test_bad_weights(tmp_path):
    old = load()
    for matrix in (np.zeros((9, 12)), np.full((9, DIM), np.nan)):
        np.savez(tmp_path / "bad.npz", **old, sweep=matrix)
        with pytest.raises(ValueError, match="invalid R14"):
            load(tmp_path / "bad.npz")


@pytest.mark.skipif(
    not (OUT / "r14c.npz").exists() or not bench.old.BAG.exists(),
    reason="local training run",
)
def test_regression_with_final_checkpoint():
    w = load(OUT / "r14c.npz")
    jobs = [bench.suite("new")[733], bench.suite("edge")[0], bench.suite("latest")[0]]
    with bench.pool(1) as ex:
        rows = bench.batch(ex, jobs, bench.inputs(jobs) @ w)
    for r in rows:
        assert not r["fault"] and max(r["speed"], r["guard"], r["torque"]) < 1
    assert rows[-1]["ok"]


@pytest.mark.skipif(
    not (OUT / "r14c.npz").exists() or not bench.old.BAG.exists(),
    reason="local training run",
)
def test_reused_branch_against_direct_closed_loop():
    early = load(OUT / "r14c.npz")
    late = load(OUT / "late.npz")
    jobs = bench.suite("latest")
    x = bench.inputs(jobs)
    idx = np.flatnonzero((x @ early)[:, -1] <= 0)
    assert len(idx) > 0
    pairs = [jobs[i] for i in idx]
    with bench.pool(1) as ex:
        direct = bench.batch(ex, pairs, (x @ early)[idx])
        reused = bench.batch(ex, pairs, (x @ late)[idx])
    assert direct == reused
