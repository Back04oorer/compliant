"""The release package must exercise all new heads without missing retry decisions."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.produce_separation import runtime
from scripts.produce_smooth.runtime import Smooth
from scripts.produce_wrist.policy import Wrist
from sim.piper_fast_grasp.produce_probe import CARRY, CLEAR, CLOSING, VIEW
from sim.piper_fast_grasp.produce_probe_session import MeasuredProbe
from sim.piper_fast_grasp.produce_recovery import LIFT, OPEN


def sample(phase, z, *events):
    return {
        "phase": phase,
        "tip_z": z,
        "jaw_request": 0.018 if phase == "probe" else 0.084,
        "r17_decisions": list(events),
    }


def trial():
    return [
        sample("probe", 0.02, [CLOSING, "lift"]),
        sample("probe", 0.028),
        sample("reopen", 0.04, [CARRY, "open"], [CLEAR, "lift"]),
        sample("reopen", 0.05),
        sample("observe", 0.08),
        sample("descend", 0.10, [VIEW, "pick"]),
        sample("probe", 0.03, [CLOSING, "lift"]),
        sample("swing", 0.05, [CARRY, "swing"]),
    ]


def test_same_tick_decisions_and_each_closed_lift():
    a = SimpleNamespace(
        ticks=3,
        tick_decisions=[1, 3, 3],
        stages=[CLOSING, CARRY, CLEAR],
        policy=SimpleNamespace(trace=[[None, None, i] for i in (LIFT, OPEN, LIFT)]),
    )
    assert runtime.Release.decisions_this_tick(a) == trial()[2]["r17_decisions"]
    a.ticks += 1
    assert not runtime.Release.decisions_this_tick(a)
    runtime.verify_lifts(trial())
    runtime.verify_lifts(trial()[:5])


@pytest.mark.parametrize(
    ("i", "changes"),
    [
        (0, {"jaw_request": 0.084}),
        (2, {"r17_decisions": [[CLEAR, "lift"]]}),
        (2, {"r17_decisions": [[CLEAR, "lift"], [CARRY, "open"]]}),
        (2, {"tip_z": 0.029}),
        (6, {"jaw_request": 0.025}),
        (7, {"r17_decisions": [[CARRY, "open"]]}),
        (7, {"tip_z": 0.039}),
    ],
)
def test_missing_or_invalid_probe_is_rejected(i, changes):
    rows = trial()
    rows[i].update(changes)
    with pytest.raises(RuntimeError):
        runtime.verify_lifts(rows)


@pytest.mark.skipif(not (runtime.OUT / "r17d.npz").exists(), reason="local model")
def test_runtime_matches_offline_release_layers():
    class Live(runtime.Release, Smooth, Wrist, MeasuredProbe):
        pass

    actor = Live.trained()
    runtime.attach(actor)
    with np.load(runtime.OUT / "r17d.npz") as w:
        for attr, key in [
            ("flow_weights", "flow"),
            ("sweep_weights", "sweep"),
            ("blend_weights", "blend"),
            ("recovery_weights", "recover"),
            ("weights17", "separation"),
            ("coef", "coef"),
        ]:
            np.testing.assert_array_equal(getattr(actor, attr), w[key])
    with pytest.raises(TypeError):
        runtime.attach(MeasuredProbe.trained())
