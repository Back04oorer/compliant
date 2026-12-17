"""Regression on measured control inputs and simulated closed loops only."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")

from scripts.produce_speed_real import compare
from scripts.produce_speed_real.session import LOG, OUT, attempts, replay
from sim.piper_fast_grasp import produce_speed_check as check
from sim.piper_fast_grasp import produce_speed_real as real
from sim.piper_fast_grasp.produce_banana import Banana
from sim.piper_fast_grasp.produce_uplift import Uplift


@pytest.mark.skipif(
    not (LOG.exists() and (OUT / "selected.npz").exists()), reason="local trial"
)
def test_recorded_late_lemon_does_not_replay_last_target():
    rows, end = list(attempts())[1]
    assert rows[-1]["fruit"] == "lemon" and len(rows) == 193
    info, error = replay(Banana(), rows, end)
    assert np.max(error) < 1e-6
    assert info == {"flow_ticks": 100, "open_tick": 73, "horizon_hold": True}


@pytest.mark.parametrize(
    "start,width,speed,accept",
    [
        (73, 0.070, 0.14, True),
        (73, 0.053, 0.14, False),
        (73, 0.070, 0.65, False),
        (83, 0.070, 0.14, False),
        (101, 0.070, 0.14, False),
        (66, 0.070, 0.14, True),
    ],
)
def test_late_release_requires_open_and_damped_feedback(
    monkeypatch, start, width, speed, accept
):
    d = SimpleNamespace(qpos=np.array([0.0, 0.026, -0.026]), qvel=np.array([0.0]))
    fake = SimpleNamespace(
        resume=None,
        base={},
        group=3,
        d=d,
        pos=[0],
        vel=[0],
        fingers=[1, 2],
        reach_commands=lambda *_: iter(()),
        pick_throw=lambda *_: iter(()),
        pick_params=lambda _: None,
    )

    def swing(*args):
        for i in range(100):
            yield (
                i,
                max(0, i + 1 - start),
                None,
                None,
                None,
                [0.0],
                0.084 if i >= start else 0.05,
            )
        d.qpos[1:] = [width / 2, -width / 2]
        d.qvel[:] = speed

    monkeypatch.setattr(real, "condition", lambda *_: {})
    monkeypatch.setattr(real, "swings", swing)
    commands = real.Measured.motion_steps(fake, "lemon")
    if accept:
        assert len(list(commands)) == 100
        assert fake.timing["horizon_hold"] == (start > 66)
    else:
        with pytest.raises(RuntimeError, match="未完成开爪"):
            list(commands)


requires_weights = pytest.mark.skipif(
    not all(
        p.exists()
        for p in (
            OUT / "selected.npz",
            Path("outputs/banana_retry/selected.npz"),
            real.WEIGHTS,
        )
    ),
    reason="local policy files required",
)


@requires_weights
def test_one_of_each_no_homing_no_rate_change(monkeypatch):
    monkeypatch.setattr(check, "Measured", Uplift)
    rows = check.check()
    assert [x[0]["phase"] for x in rows] == ["approach", "transfer", "transfer"]
    for seq in rows:
        assert any(r["jaw_request"] == 0.084 for r in seq if r["phase"] == "swing")
        assert np.abs(np.diff([r["target"][7] for r in seq])).max() <= 0.00160001
        assert np.max(np.abs([r["qd_in"] for r in seq])) < 5.0


@requires_weights
@pytest.mark.skipif(
    not (LOG.exists() and compare.carrot.LOG.exists()), reason="local trials"
)
@pytest.mark.parametrize("index", [3, 4])
def test_recorded_carrot_grip(index):
    compare.init()

    def sim(step):
        return compare.run((step, index, 0, 0, True, 0.0))

    baseline = sim("base")
    new = sim("r5")
    assert baseline["both"] == 0 and baseline["lift"] < 0.01
    assert new["gap"] < baseline["gap"] - 3
    assert new["both"] > 25 and new["lift"] > 0.10
    assert not new["hit"] and new["peak"] < 5


@requires_weights
@pytest.mark.skipif(
    not (LOG.exists() and compare.carrot.LOG.exists()), reason="local trials"
)
@pytest.mark.parametrize(
    "index,seed,shape,jitter",
    [(4, 912568, 0, False), (3, 825083, 1, True), (5, 782011, 2, True)],
)
def test_low_fit_table_clearance(index, seed, shape, jitter):
    compare.init()
    row = compare.run(("r5", index, seed, shape, jitter, 0.0))
    assert not row["hit"] and row["lift"] > 0.10 and row["peak"] < 5.0
