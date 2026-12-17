"""Device-free checks for the r12 adapter."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from scripts.produce_smooth import runtime
from scripts.produce_smooth.policy import OUT, Smooth
from scripts.produce_wrist.policy import Wrist
from sim.piper_fast_grasp.produce_probe_session import MeasuredProbe


class Measured(Smooth, Wrist, MeasuredProbe):
    pass


def test_corrupt_weights_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "OUT", tmp_path)
    (tmp_path / "r12.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="权重校验失败"):
        runtime.attach(Measured.__new__(Measured))


@pytest.mark.skipif(not (OUT / "r12.npz").exists(), reason="needs 5090 r12 files")
def test_measured_actor_wiring():
    a = Measured.trained()
    runtime.attach(a)
    assert a.coef.shape == (9, 16)
    assert a.pd_target.__func__ is Smooth.pd_target
    assert a.velocity_input.__func__ is Smooth.velocity_input
    assert a.begin.__func__ is Smooth.begin
    a.diagnostics = True
    with pytest.raises(ValueError, match="未加载"):
        runtime.attach(a)


def test_offline_trace_must_use_corrected_estimate():
    rows = [
        {"qd_in": [0.0] * 7},
        {
            "qd_in": [0.2] * 7,
            "policy_qd": [0.36] * 7,
            "phase": "descend",
            "r12_guard_peak": 0.82,
        },
    ]
    with pytest.raises(RuntimeError, match="速度修正"):
        runtime.verify_feedback(rows)
    rows[1]["policy_qd"] = np.full(7, 0.24).tolist()
    runtime.verify_feedback(rows)
    rows[1]["r12_guard_peak"] = 1.0
    with pytest.raises(RuntimeError, match="速度检查"):
        runtime.verify_feedback(rows)
