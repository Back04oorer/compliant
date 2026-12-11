"""Derived sessions must preserve source evidence and keep checks out of fitting."""

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import observations

from stereo_calibration import reprocessing
from stereo_calibration.calibration import Calibration
from stereo_calibration.config import CameraConfig
from stereo_calibration.guidance import VALIDATION_GOALS
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.session import Session


def hashes(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


def source_session(path, monkeypatch, lens_model="fisheye"):
    board, views, K, D, R, T = observations(12, lens_model=lens_model)
    T = T.reshape(3, 1)
    camera = CameraConfig(swap=True, lens_model=lens_model)
    model = Calibration(views[0].image_size, K, D, K, D, R, T,
                        *horizontal_rectification(K, D, K, D, views[0].image_size, R, T,
                                                  lens_model=lens_model),
                        (0, 0, 0), lens_model)
    session = Session.create(path, board, camera)
    for index, observation in enumerate(views):
        # Test unequal, partial observations as well as full boards.
        if index == 3:
            observation.left_ids = observation.left_ids[:-3]
            observation.left_points = observation.left_points[:-3]
            observation.right_ids = observation.right_ids[2:]
            observation.right_points = observation.right_points[2:]
        stale = copy.deepcopy(observation)
        stale.left_points += .25
        if index == 9:
            session.accept_fit({"capture_ids": session.training_snapshot()["capture_ids"],
                                "model": model.to_dict(), "diagnostics": {
                                    "readiness": {"passed": True}}})
        frame = np.full((720, 2560, 3), index, np.uint8)
        session.append(frame, stale, role="training" if index < 9 else "validation",
                       frame_id=index, goals=[] if index < 9 else ["check-centre"],
                       signature=None, quality=[],
                       region=None if index < 9 else "check-centre")
    session.data["captures"][0].update(undone=True, exclusion_reason="Previously excluded")
    session.phase("validating")
    session.validate()
    session.close()
    calls = []

    def detect(self, frame, swap=False, *, full=True):
        index = int(frame[0, 0, 0])
        calls.append((index, swap, full))
        if index == 11:
            raise cv2.error("Deliberate held-out detection failure")
        view = copy.deepcopy(views[index])
        if index == 10:
            view.right_points[:, 1] += 6
        return view, [{"corners": len(view.left_ids)}, {"corners": len(view.right_ids)}]

    monkeypatch.setattr(reprocessing.Detector, "observe", detect)
    return session, views, calls


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_reprocessing_uses_originals_preserves_roles_and_requires_fresh_checks(
    tmp_path, monkeypatch, lens_model,
):
    source, views, calls = source_session(tmp_path / "source", monkeypatch, lens_model)
    original = hashes(source.path)
    captured = []
    fit = reprocessing.fit_snapshot

    def checked_fit(snapshot, **kwargs):
        captured.append(copy.deepcopy(snapshot))
        return fit(snapshot, **kwargs)

    monkeypatch.setattr(reprocessing, "fit_snapshot", checked_fit)
    output = tmp_path / "derived"
    summary = reprocessing.reprocess_session(source.path, output)
    assert hashes(source.path) == original
    assert calls == [(i, True, True) for i in range(12)]
    assert captured[0]["lens_model"] == lens_model
    assert captured[0]["capture_ids"] == [c["id"] for c in source.data["captures"][1:9]]
    for current, expected in zip(captured[0]["observations"], views[1:9]):
        np.testing.assert_array_equal(current["left_points"], expected.left_points)
        np.testing.assert_array_equal(current["right_ids"], expected.right_ids)
    assert (output / "provenance/source-session.json").read_bytes() == (
        source.path / "session.json").read_bytes()
    derived = Session(output)
    try:
        assert derived.board == source.board and derived.camera == source.camera
        assert len(derived.data["captures"]) == 12
        assert len(derived.data["candidates"]) == 1
        assert derived.candidate["id"] != source.candidate["id"]
        assert summary["training_captures"] == 8
        assert summary["regression_checks"] == 3
        assert not summary["passed"] and not summary["fresh_passed_regions"]
        assert set(summary["required_fresh_goals"]) == {g.key for g in VALIDATION_GOALS}
        checks = derived.candidate["report"]["validation_views"]
        assert len(checks) == 3
        assert not checks[1]["passed"] and not checks[2]["passed"]
        assert all(v["reused"] and not v["active"] for v in checks)
        for capture in derived.data["captures"]:
            assert (output / capture["frame"]).read_bytes() == (
                source.path / capture["frame"]).read_bytes()
        assert derived.data["captures"][0]["undone"]
        assert "detection_error" in derived.data["captures"][-1]["source_capture"]
        # A reprocessed check cannot gain credit even on an ID collision.
        imported = derived.captures("validation")[0]
        imported["candidate"] = derived.candidate["id"]
        assert not derived.validate()["fresh_passed_regions"]
        # Reopening/refitting keeps imported checks visible without fitting them.
        snapshot = derived.training_snapshot()
        derived.new_round(reason="Test next candidate")
        assert derived.captures("validation") == []
        derived.accept_fit({"capture_ids": snapshot["capture_ids"],
                            "model": derived.data["candidates"][0]["model"],
                            "diagnostics": derived.data["candidates"][0]["diagnostics"]})
        assert len(derived.validate()["validation_views"]) == 3
        assert not derived.candidate["report"]["fresh_passed_regions"]
    finally:
        derived.close()


@pytest.mark.parametrize("problem", ["missing", "decode", "resolution", "outside",
                                     "duplicate", "model", "version"])
def test_bad_source_never_publishes_or_changes_source(tmp_path, monkeypatch, problem):
    session, _, _ = source_session(tmp_path / "source", monkeypatch)
    data = session.data
    first = session.path / data["captures"][0]["frame"]
    if problem == "missing":
        first.unlink()
    elif problem == "decode":
        first.write_bytes(b"not a PNG")
    elif problem == "resolution":
        cv2.imwrite(str(first), np.zeros((20, 40, 3), np.uint8))
    elif problem == "outside":
        data["captures"][0]["frame"] = "../unrelated.png"
    elif problem == "duplicate":
        data["captures"][1]["id"] = data["captures"][0]["id"]
    elif problem == "model":
        data["camera"]["lens_model"] = "pinhole"
    else:
        data["version"] = 2
    (session.path / "session.json").write_text(json.dumps(data))
    original = hashes(session.path)
    with pytest.raises((ValueError, FileNotFoundError)):
        reprocessing.reprocess_session(session.path, tmp_path / "output")
    assert hashes(session.path) == original
    assert not (tmp_path / "output").exists()
    assert not list(tmp_path.glob(".reprocess-*"))


def test_reprocessing_protects_existing_paths_and_active_writer(tmp_path, monkeypatch):
    source, _, _ = source_session(tmp_path / "source", monkeypatch)
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep").write_text("unrelated")
    for output in [existing, source.path, source.path / "child", tmp_path]:
        with pytest.raises(ValueError, match="separate|already exists"):
            reprocessing.reprocess_session(source.path, output)
    assert (existing / "keep").read_text() == "unrelated"
    writer = Session(source.path)
    try:
        with pytest.raises(ValueError, match="writer"):
            reprocessing.reprocess_session(source.path, tmp_path / "output")
    finally:
        writer.close()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("problem", ["fit", "changed_source", "competing_output", "publish"])
def test_interrupted_reprocessing_does_not_publish_a_partial_session(tmp_path, monkeypatch, problem):
    source, _, _ = source_session(tmp_path / "source", monkeypatch)
    output = tmp_path / "output"
    original = hashes(source.path)

    def fit(snapshot, **kwargs):
        if problem == "fit":
            raise ValueError("Fit failed; do not drop training images")
        if problem == "changed_source":
            with (source.path / "session.json").open("a") as stream:
                stream.write("\n")
        elif problem == "competing_output":
            output.mkdir()
            (output / "keep").write_text("competing output")
        return {"capture_ids": snapshot["capture_ids"], "model": source.candidate["model"],
                "diagnostics": {"readiness": {"passed": True}}}

    monkeypatch.setattr(reprocessing, "fit_snapshot", fit)
    if problem == "publish":
        rename = Path.rename

        def interrupted(path, target):
            if path.name == "session.json":
                raise OSError("Interrupted before publishing the manifest")
            return rename(path, target)

        monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises((ValueError, OSError)):
        reprocessing.reprocess_session(source.path, output)
    if problem == "competing_output":
        assert (output / "keep").read_text() == "competing output"
        assert not (output / "session.json").exists()
    else:
        assert not output.exists()
    if problem != "changed_source":
        assert hashes(source.path) == original
    assert not list(tmp_path.glob(".reprocess-*"))
