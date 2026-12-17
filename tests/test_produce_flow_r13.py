"""Offline regressions for the R13 branch. No camera, bridge or arm."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.produce_flow import bench
from scripts.produce_flow.policy import DIM, OUT, Continuous, load_head
from scripts.produce_smooth.policy import Smooth
from sim.piper_fast_grasp.produce_speed_real import Measured


class Base:
    velocity_input = staticmethod(Measured.velocity_input)

    def begin(self, selection, seed):
        pass

    def motion_steps(self, name):
        yield "approach", None, 0.08
        for _ in range(24):
            yield "descend", None, 0.08
        yield "close", None, 0.018
        yield "reopen", None, 0.084

    def pd_target(self, phase, q, gap):
        return q


class Example(Continuous, Smooth, Base):
    def __init__(self, n=DIM - 2):
        self.flow_action = None if n is None else np.zeros(n)
        self.pos = self.vel = np.arange(7)
        self.kp = self.kd = np.ones(7)
        self.d = SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7))
        self.begin(None, None)


def test_jaw_ablation_keeps_every_original_command():
    old = Example(None)
    off = Example()
    assert (old.brake_ticks, off.brake_ticks) == (4, 0)
    assert list(old.motion_steps("lemon")) == list(off.motion_steps("lemon"))
    w = np.array([gap for _, _, gap in Example(DIM).motion_steps("lemon")])
    assert w[-2:].tolist() == [0.018, 0.084]
    assert np.all(np.diff(w[:-2]) <= 0) and w[-3] == pytest.approx(0.070)
    with pytest.raises(ValueError):
        Example(1)


@pytest.mark.parametrize(
    "v,prev,label", [(3.15, 3.1, "原始反馈"), (2.85, 2.25, "独立外推")]
)
def test_probe_independent_estimates(v, prev, label):
    a = Example()
    a.prev_phase = "probe"
    with pytest.raises(ValueError, match=label):
        a.velocity_input(np.full(7, v), np.full(7, prev))


def test_rate_elapsed_and_episode_boundary():
    a = Example()
    a.prev_phase = "descend"
    a.sample_stamp = 0.01
    v = np.full(7, 0.12)
    np.testing.assert_array_equal(
        a.velocity_input(v, 0 * v), Measured.velocity_input(v, 0 * v)
    )
    a.prev_phase = "probe"
    a.sample_stamp = 0.03
    a.velocity_input(2 * v, v)
    np.testing.assert_allclose(a.last_rate, v / 2)
    a.velocity_input(2 * v, 2 * v)
    np.testing.assert_allclose(a.last_rate, v / 2)
    a.begin(None, None)
    assert a.last_clock is None and not a.last_rate.any()


def test_lift_memory_smooths_step():
    a = Example()
    y = a.pd_target("probe", np.ones(7), 0.018)
    np.testing.assert_allclose(y, 0.78)
    a.swing_index13 = 0
    y = a.pd_target("swing", np.ones(7), 0.018)
    np.testing.assert_allclose(y, 1.025 + 0.33 * (0.78 - 1.025))


def test_open_feedback_changes_only_post_release_commands():
    a, b = Example(DIM + 1), Example(DIM + 1)
    a.flow_action[-3:] = 1
    for actor in [a, b]:
        actor.begin(None, None)
        actor.swing_index13 = actor.open_ticks = 0

    def commands(gap):
        return [actor.pd_target("swing", np.ones(7), gap) for actor in [a, b]]

    np.testing.assert_array_equal(*commands(0.018))
    actual, baseline = commands(0.084)
    assert np.all(actual < baseline)
    assert a.open_ticks == 1


@pytest.mark.skipif(not (OUT / "r13.npz").exists(), reason="local checkpoint")
def test_checkpoint_and_rejection(tmp_path):
    path = OUT / "r13.npz"
    assert load_head(path).shape == (9, DIM + 1)
    with np.load(path) as f:
        w = dict(f)
    for key in ("flow", "coef"):
        data = w[key].copy()
        data[0, 0] = np.nan
        np.savez(tmp_path / "bad.npz", **{**w, key: data})
        with pytest.raises(ValueError):
            load_head(tmp_path / "bad.npz")


@pytest.mark.skipif(
    not bench.BAG.exists() or not (OUT / "r13.npz").exists(),
    reason="local training data",
)
def test_edge_banana_and_carrot_recovery():
    jobs = [
        bench.cases(np.random.default_rng(36347), 240, 45000000)[171],
        bench.suite("grid")[1603],
    ]
    starts = bench.base.logs() + bench.latest()[0]
    x = bench.inputs(jobs, starts)
    with bench.pool(1) as ex:
        old, new, edge = bench.batch(
            ex, [jobs[0], *jobs], [None, *(x @ load_head(OUT / "r13.npz"))]
        )
    assert not edge["fault"] and edge["status"] in (
        "swing",
        "no_target",
        "expired",
        "pause",
    )
    assert new["ok"] and old["ok"] and new["retry"] == 1 and not new["fault"]
    assert new["guard"] < 1 and new["torque"] < 1 and new["speed"] < 1
    assert new["dip"] < old["dip"] and new["valley"] > old["valley"]
