"""Exercise the r10 entry point without opening devices."""

import io
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sim.piper_fast_grasp import produce_probe_live as live


def test_menu_required(monkeypatch):
    monkeypatch.delenv("BRIAN_STUDENT_MUX_ID", raising=False)
    with pytest.raises(ValueError, match="TUI"):
        live.main()


@pytest.mark.parametrize("answer", [b"", b"RUN\n"])
def test_run_gate(monkeypatch, answer):
    monkeypatch.setattr(
        sys, "argv", ["test", "--after-homing", "--topcam", "centered", "--wait-run"]
    )
    monkeypatch.setenv("BRIAN_STUDENT_MUX_ID", "offline")
    monkeypatch.setenv("BRIAN_STUDENT_TOPCAM", "centered")
    monkeypatch.setenv("NERO_RIGHT_FOLLOWER_CAN", "test:sim")
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(answer)))
    events = []

    def fake_open(name, value):
        events.append(name)
        return nullcontext(value)

    fake = SimpleNamespace(
        quiet_preload=nullcontext,
        calibration=lambda: ("cam", None, None, None),
        PreviewModels=lambda *args: None,
        BatchTracker=lambda models: None,
        CameraView=lambda *args: SimpleNamespace(),
        resolve_can=lambda iface: iface,
        frames=lambda *args: fake_open("frames", None),
        LiveFeedback=lambda *args, **kw: fake_open(
            "feedback", SimpleNamespace(read=None)
        ),
        command_pipe=lambda: fake_open("bridge", None),
    )
    monkeypatch.setitem(sys.modules, live.__package__ + ".produce_once_live", fake)
    monkeypatch.setattr(live, "new_session", lambda: "r10")
    monkeypatch.setattr(live, "zone", lambda *args: None)
    monkeypatch.setattr(
        live, "window", lambda _stream, _view, loop, *args: events.append(loop)
    )
    live.main()
    assert events == (["frames", "feedback", "bridge", "r10"] if answer else [])


def test_reject_legacy_or_wrong_phase():
    rows = [
        {
            "phase": "probe",
            "jaw_request": 0.018,
            "tip_z": 0.02,
            "decision_stage": 0,
            "decision": "lift",
        },
        {
            "phase": "reopen",
            "jaw_request": 0.084,
            "tip_z": 0.045,
            "decision_stage": live.CARRY,
            "decision": "open",
        },
    ]
    live.verify_trials([rows])
    rows[0]["jaw_request"] = 0.084
    with pytest.raises(RuntimeError, match="闭爪"):
        live.verify_trials([rows])
