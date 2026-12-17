"""Legion shadow trials must only consume each measured prop once."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sim.piper_fast_grasp import produce_relay_shadow as shadow
from sim.piper_fast_grasp.produce_continuous import Feeder, fast, ppo, run
from sim.piper_fast_grasp.produce_relay import Relay
from sim.piper_fast_grasp.produce_speed import BASE

pytestmark = pytest.mark.skipif(
    not shadow.WEIGHTS.exists() or not Path("outputs/produce_dr_01/long.npz").exists(),
    reason="Local NERO checkpoints required",
)


def test_shadow_does_not_repeat_the_same_observation():
    table = shadow.Shadow()
    pose = np.eye(4)
    pose[:3, 3] = [-0.3984, 0.026, 0.0228]
    pose[0, 0] = pose[1, 1] = -1.0
    lock = shadow.Lock("carrot", shadow.Track("carrot-1", pose, 0.0, hits=2))
    assert table.supply(lock)
    for _ in range(350):
        table.advance_shadow()
    assert not table.fault and table.completed == 1
    assert not table.supply(lock)
    assert table.supply(
        shadow.Lock("carrot", shadow.Track("carrot-2", pose, 4.0, hits=2))
    )


def test_speed_fault_latches_in_shadow(monkeypatch):
    table = shadow.Shadow()

    def overspeed():
        raise fast.SpeedLimit

    monkeypatch.setattr(table, "step", overspeed)
    table.advance_shadow()
    assert table.fault == "speed"
    monkeypatch.setattr(table, "step", lambda: pytest.fail("resumed after fault"))
    table.advance_shadow()


def test_speed_shadow_replays_real_initial_state():
    path = Path("outputs/produce_wrist/legion_153018.jsonl")
    if not path.exists():
        pytest.skip("Local carrot capture required")
    result = shadow.from_log(path)
    assert result["weights"] == "outputs/produce_speed/edges/selected.npz"
    assert result["simulated"]["status"] == "ok"
    peaks = result["simulated_joint_peaks_rad_s"]
    assert len(peaks) == 7
    assert max(peaks) == result["simulated_peak_rad_s"] < fast.MAX_SPEED


@pytest.mark.skipif(not BASE.exists(), reason="Original relay checkpoint required")
@pytest.mark.parametrize("seed", [951042, 951073])
def test_known_overspeed_cases_must_stop_or_complete_within_limits(seed):
    table = Relay(seed, BASE)
    try:
        list(run(table, Feeder(ppo.NAMES, 6)))
    except fast.SpeedLimit:
        assert table.peak > fast.MAX_SPEED
        assert np.max(np.abs(table.speeds)) > fast.MAX_SPEED
    else:
        assert table.completed == 6 and table.peak <= fast.MAX_SPEED
