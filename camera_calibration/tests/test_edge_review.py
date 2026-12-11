"""Recorded failures exercise recovery without opening a camera or refitting checks."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from synthetic import observations, regional_observations

from stereo_calibration.calibration import Calibration
from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.guidance import VALIDATION_GOALS
from stereo_calibration.observations import Observation
from stereo_calibration.session import Session, atomic_json, fit_snapshot
from stereo_calibration.validation import view_metrics
from stereo_calibration.verification import evaluate_saved_checks, quality_statuses


@pytest.fixture(scope="module")
def recorded():
    return json.loads((Path(__file__).parent / "data/recorded_edge_verification.json").read_text())


def recorded_session(path, data, key, checks):
    source = data["candidates"][key]
    session = Session.create(path, BoardConfig(**data["board"]), CameraConfig(**data["camera"]))
    selected = set(source["training_captures"]) | set(checks)
    session.data["captures"] = copy.deepcopy([c for c in data["captures"] if c["id"] in selected])
    candidate = {k: copy.deepcopy(source[k]) for k in ("id", "created_at", "training_captures", "model")}
    candidate.update(diagnostics={"readiness": copy.deepcopy(source["readiness"])}, report=None)
    session.data.update(candidates=[candidate], current_candidate=key, phase="validating")
    result_dir = path / "results" / key
    result_dir.mkdir(parents=True)
    atomic_json(result_dir / "candidate.json", candidate)
    session.save()
    return session


@pytest.mark.parametrize("key", ["fbdc5c46e1ce", "a2a86654ad53"])
def test_historical_stability_transition_and_retained_ids_are_unchanged(recorded, key):
    candidate = recorded["candidates"][key]
    captures = {c["id"]: c for c in recorded["captures"]}
    snapshot = {"board": recorded["board"], "lens_model": "fisheye",
                "capture_ids": candidate["training_captures"],
                "observations": [captures[k]["observation"] for k in candidate["training_captures"]]}
    result = fit_snapshot(snapshot)
    # The per-eye fits and stereo registration still reproduce the historical candidate;
    # joint stereo refinement (docs/edge-root-cause-20261103.md) then deliberately changes it.
    joint = result["diagnostics"]["joint_refinement"]
    np.testing.assert_allclose(joint["initial_rms_px"], candidate["model"]["rms"], atol=1e-7)
    assert joint["applied"] and joint["converged"]
    assert joint["after_rms_px"] < joint["before_rms_px"]
    readiness = result["diagnostics"]["readiness"]
    assert not readiness["passed"]
    worst, influential = {"fbdc5c46e1ce": (0.704413, "73fe2d39ba29"),
                          "a2a86654ad53": (0.632957, "ee062cc315f2")}[key]
    assert readiness["worst_shift_px"] == pytest.approx(worst, abs=1e-4)
    assert readiness["worst_shift_px"] < candidate["readiness"]["worst_shift_px"]
    assert readiness["influential_capture"] == influential
    removed = {eye: [[c["image"], c["corner_id"]] for c in rows]
               for eye, rows in result["diagnostics"]["removed_training_corners"].items()}
    assert removed == candidate["removed_corners"]


@pytest.mark.parametrize("key,centre,first,second,p95,visible", [
    ("55abcdf3abe2", "d9c8e995c556", "637eaa3e7a52", "58d15ce6ed99", 3.045274660138631, 7),
    ("a92556e6336c", "6a00bcb5dbed", "c3b8c5d722c9", "4a99f9eec82d", 4.655759345118701, 6),
])
def test_recorded_repeated_edge_failure_starts_bounded_training_and_preserves_fit(
    tmp_path, recorded, key, centre, first, second, p95, visible
):
    path = tmp_path / "recorded"
    session = recorded_session(path, recorded, key, [centre, first])
    artifact = path / "results" / key / "candidate.json"
    original_artifact = artifact.read_bytes()
    original_captures = copy.deepcopy(session.data["captures"])
    controller = Controller(session=session)
    try:
        assert controller.phase == "validating"  # First failure gets one automatic recapture.
        assert session.candidate["report"]["fresh_passed_regions"] == ["check-centre"]
        historical_failure = next(v for v in session.candidate["report"]["validation_views"]
                                  if v["name"] == first)
        assert not historical_failure["passed"]
        second_capture = next(c for c in recorded["captures"] if c["id"] == second)
        session.data["captures"].append(copy.deepcopy(second_capture))
        controller.after_capture()
        controller.publish()
        state = controller.state()
        # A second calibration failure adds training there automatically: no review pause.
        assert state["phase"] == "collecting" and not state["paused"]
        request = session.data["training_request"]
        region = second_capture["region"]
        assert request["trigger"] == {"kind": "region", "region": region}
        assert "round 1 of 2" in request["reason"]
        name = region.removeprefix("check-")
        assert f"corner-{name}" in request["goals"]
        assert request["corner_targets"][name] > controller.corner_counts[name]
        assert session.candidate is None and len(session.data["candidates"]) == 1
        old = session.data["candidates"][0]
        assert old["id"] == key and not old["report"]["passed"]
        failure = next(v for v in old["report"]["validation_views"] if v["name"] == second)
        assert failure["geometry_passed"]
        assert failure["acceptance_metric"] == "perspective_rectified"  # Original policy kept.
        assert failure["p95_px"] == pytest.approx(p95, abs=1e-6)
        assert failure["rectified"]["in_view"]["count"] == visible
        assert state["progress"]["checks_remaining"] == 9
        assert session.data["captures"][:-1] == original_captures
        assert artifact.read_bytes() == original_artifact
    finally:
        controller.close()

    controller = Controller(session=Session(path))
    try:
        assert controller.phase == "collecting"
        assert controller.session.data["training_request"] == request
        assert controller.next_goal.key == f"corner-{name}"
        assert artifact.read_bytes() == original_artifact
    finally:
        controller.close()


def test_quality_statuses_require_current_complete_evidence_and_ignore_replaced_checks():
    board, _, K, D, R, T = observations(9)
    from stereo_calibration.rectification import horizontal_rectification
    model = Calibration((1280, 720), K, D, K, D, R, T,
                        *horizontal_rectification(K, D, K, D, (1280, 720), R, T),
                        (0., 0., 0.))
    captures = [{"id": str(i), "candidate": "current", "region": goal.key, "goals": [goal.key],
                 "observation": dict(view.to_dict(), name=str(i))}
                for i, (goal, view) in enumerate(zip(VALIDATION_GOALS, regional_observations(board, K, D, R, T)))]

    def evaluate(rows):
        report = evaluate_saved_checks(rows, model, board, "current")
        report["readiness"] = {"passed": True}
        return report

    report = evaluate(captures)
    assert quality_statuses(report) == {"geometry_status": "passed", "rectification_status": "passed"}
    assert quality_statuses(evaluate(captures[:-1])) == {
        "geometry_status": "pending", "rectification_status": "pending"}
    # Native geometry can pass independently while a rectification measurement fails.
    report["validation_views"][0].update(passed=False, vertical_diagnostic_passed=False,
                                        issues=[{"kind": "rectification", "metric": "p95_px"}])
    assert quality_statuses(report) == {"geometry_status": "passed", "rectification_status": "failed"}
    bad = copy.deepcopy(captures[0])
    bad["observation"]["right_points"] = (np.array(bad["observation"]["right_points"]) + [0, 6]).tolist()
    bad["observation"]["name"] = "bad"
    report = evaluate([bad, *captures])
    assert not report["validation_views"][0]["passed"]
    assert report["validation_views"][0]["superseded_by"] == "0"
    assert set(quality_statuses(report).values()) == {"passed"}
    bad["candidate"] = "historical"
    assert set(quality_statuses(evaluate([bad, *captures])).values()) == {"passed"}
    report = evaluate([*captures[1:], bad | {"candidate": "current"}])
    assert quality_statuses(report)["geometry_status"] == "failed"
    assert not report["passed"]


def test_preview_projection_cannot_hide_recorded_full_field_failure(recorded):
    candidate = recorded["candidates"]["55abcdf3abe2"]
    model = Calibration.from_dict(candidate["model"])
    view = Observation.from_dict(next(c["observation"] for c in recorded["captures"]
                                     if c["id"] == "58d15ce6ed99"))
    board = BoardConfig(**recorded["board"])
    metrics = ("perspective_rectified", "equal_angle")
    before = {m: view_metrics(view, model, board, acceptance=m) for m in metrics}
    model.P1[:2] *= .2
    model.P2[:2] *= .2
    # Neither the historical nor the equal-angle check depends on the stored preview projection.
    for metric in metrics:
        assert before[metric] == view_metrics(view, model, board, acceptance=metric)
    # The historical candidate keeps its perspective policy, under which this view fails.
    assert before["perspective_rectified"]["geometry_passed"]
    assert not before["perspective_rectified"]["passed"]
    # Equal-angle measurement removes the wide-angle magnification for this same view.
    assert before["equal_angle"]["median_px"] < before["perspective_rectified"]["median_px"]
