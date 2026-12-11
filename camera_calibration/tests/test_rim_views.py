"""Wide fisheye rims: views OpenCV cannot condition are set aside, not fatal; far-corner
targets stay inside the image circle; set-aside views never count as corner support."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import observations

from stereo_calibration import intrinsics
from stereo_calibration.calibration import Calibration, fit
from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.guidance import CORNER_TARGET_DEG, CORNER_TARGETS, corner_target
from stereo_calibration.observations import Observation
from stereo_calibration.session import Session

FIXTURE = Path(__file__).parent / "data/edge_ill_conditioned_3840x1200.json"
RIM_VIEW = "b978a56c3ca2"  # Upper right, corners ~88-90 deg off-axis in both eyes.


def recorded(count=20):
    data = json.loads(FIXTURE.read_text())
    return BoardConfig(**data["board"]), [Observation.from_dict(v) for v in data["observations"][:count]]


def test_recorded_rim_view_is_set_aside_and_the_fit_recovers():
    board, views = recorded()
    assert views[15].name == RIM_VIEW and views[0].image_size == (1920, 1200)
    model, diagnostics = fit(views, board)
    assert diagnostics["ill_conditioned_views"] == [RIM_VIEW]
    assert diagnostics["training_pairs"] == 19 and diagnostics["supplied_pairs"] == 20
    # Matches the independent 3840x1200 calibration of this camera (fx ~587 px).
    assert 570 < model.K1[0, 0] < 595 and 570 < model.K2[0, 0] < 595
    assert max(model.rms) < 0.35
    assert 55 < np.linalg.norm(model.T) < 65  # Millimetres.
    # Qualified to the outermost training corner plus a margin, short of the rim.
    assert diagnostics["qualified_deg"] == list(model.qualified_deg)
    assert all(55 < v < 90 for v in model.qualified_deg)


def test_only_named_ill_conditioned_views_are_set_aside_and_never_many(monkeypatch):
    board, views, *_ = observations(8)
    real = intrinsics.calibrate_intrinsics
    bad = {views[2].name, views[5].name}

    def flaky(items, size, **kwargs):
        names = [item.name for item in items]
        for index, name in enumerate(names):
            if name in bad:
                raise cv2.error("OpenCV(5.0.0) fisheye.cpp:806: error: (-3:Internal error) "
                                f"CALIB_CHECK_COND - Ill-conditioned matrix for input array {index} "
                                "in function 'CalibrateExtrinsics'")
        return real(items, size, **kwargs)

    monkeypatch.setattr(intrinsics, "calibrate_intrinsics", flaky)
    _, diagnostics = fit(views, board)
    assert diagnostics["ill_conditioned_views"] == [views[2].name, views[5].name]
    # More than a quarter of the views: the error stands instead of a fit on what is left.
    bad.add(views[6].name)
    with pytest.raises(cv2.error, match="CALIB_CHECK_COND"):
        fit(views, board)
    # Other numerical failures are not reinterpreted.
    monkeypatch.setattr(intrinsics, "calibrate_intrinsics",
                        lambda *a, **k: (_ for _ in ()).throw(cv2.error("other failure")))
    with pytest.raises(cv2.error, match="other failure"):
        fit(views, board)


def test_pinhole_fits_never_set_views_aside():
    board, views, *_ = observations(8, lens_model="pinhole")
    _, diagnostics = fit(views, board, lens_model="pinhole")
    assert diagnostics["ill_conditioned_views"] == []


def test_far_corner_circles_stay_inside_a_wide_image_circle():
    board, views = recorded()
    model, _ = fit(views, board)
    width, height = model.image_size
    for name, fixed in CORNER_TARGETS.items():
        target = corner_target(name, model)
        pixel = np.array([[[target[0] * width, target[1] * height]]])
        ray = cv2.fisheye.undistortPoints(pixel, model.K1, model.D1).reshape(2)
        assert abs(math.degrees(math.atan(np.linalg.norm(ray))) - CORNER_TARGET_DEG) < 0.5
        centre = model.K1[:2, 2]
        # Nearer the centre than the fixed 15% circle, which lay 70-90 deg off-axis here.
        assert np.linalg.norm(pixel.reshape(2) - centre) < np.linalg.norm(
            np.multiply(fixed, (width, height)) - centre)
    # A narrower lens (fx 700 on 1280x720, ~60 deg at the 15% circle) keeps the fixed circle.
    narrow = type("Narrow", (), {"image_size": (1280, 720), "lens_model": "fisheye",
                                 "K1": np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]]),
                                 "D1": model.D1})()
    assert all(corner_target(name, narrow) == fixed for name, fixed in CORNER_TARGETS.items())
    assert corner_target("upper-left", None) == CORNER_TARGETS["upper-left"]


def test_a_set_aside_view_does_not_count_toward_its_far_corner(tmp_path):
    board, views = recorded()
    model, _ = fit(views, board)
    session = Session.create(tmp_path / "rim", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    controller = Controller(session=session)
    try:
        controller.model, controller.fit_set_aside = model, set()
        controller.refresh_progress()
        counted = dict(controller.corner_counts)
        assert counted["upper-left"] == 1  # View 11 reaches 55 deg there in both eyes.
        # Had the fit set view 11 aside, it would not support that corner.
        controller.fit_set_aside = {views[11].name}
        controller.refresh_progress()
        assert controller.corner_counts["upper-left"] == 0
        assert controller.corner_counts["upper-right"] == counted["upper-right"]
        # The live goal's circle is the angle-based one.
        controller.session.data["training_request"] = None
        goal = next(g for g in controller.goals if g.key == "corner-upper-left")
        controller.done_goals = {g.key for g in controller.goals} - {goal.key}
        assert controller.next_goal.target == corner_target("upper-left", model)
    finally:
        controller.close()


def test_a_session_without_a_fit_starts_one_so_far_corners_can_be_measured(tmp_path):
    board, views = recorded()
    session = Session.create(tmp_path / "seed", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    path = session.path
    session.close()
    replay = Controller(session=Session(path, readonly=True), replay=True)
    try:
        assert not replay.seed_fit()  # Read-only: never fits.
    finally:
        replay.close()
    controller = Controller(session=Session(path))
    try:
        assert controller.model is None and controller.phase == "collecting"
        assert controller.seed_fit() and controller.fit_future is not None
        assert not controller.seed_fit()  # One attempt at a time.
        controller.fit_future.result(timeout=120)
        controller.check_fit()
        rim = controller.session.captures("training")[15]["observation"]["name"]
        assert controller.model is not None and controller.fit_set_aside == {rim}
        assert "rim of the lens's view" in controller.message
        assert controller.corner_counts["upper-left"] == 1
        # The same views are not refitted, even if the model were dropped.
        controller.model = None
        assert not controller.seed_fit()
    finally:
        controller.close()


def test_a_successful_fit_resolves_only_requests_made_because_fits_failed(tmp_path):
    board, views = recorded()
    session = Session.create(tmp_path / "request", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.new_round(["tilt-left", "tilt-top", "near"],
                      reason="The fit needs better pose support: Distortion mapping folds")
    path = session.path
    session.close()
    controller = Controller(session=Session(path))
    try:
        assert controller.seed_fit()
        controller.fit_future.result(timeout=120)
        controller.check_fit()
        assert controller.model is not None
        assert controller.session.data.get("training_request") is None
        event = controller.session.data["events"][-1]
        assert event["event"] == "training_request_resolved"
        assert event["goals"] == ["tilt-left", "tilt-top", "near"]
    finally:
        controller.close()
    # A request from a failed verification check is evidence-driven: never closed this way.
    reopened = Session(path)
    reopened.new_round(["tilt-left"], reason="The fit needs better pose support: x",
                       trigger={"kind": "region", "region": "check-left"})
    assert not reopened.resolve_fit_request("A provisional fit succeeded.")
    reopened.new_round(["near"], reason="Right camera needs closer views.")
    assert not reopened.resolve_fit_request("A provisional fit succeeded.")
    assert reopened.data["training_request"]["goals"] == ["near"]
    reopened.close()


def test_stability_is_assessed_on_the_views_the_fit_used():
    from stereo_calibration.calibration import Calibration
    from stereo_calibration.readiness import assess_readiness
    from stereo_calibration.session import fit_snapshot

    data = json.loads((Path(__file__).parent / "data/beyond_90deg_3840x1200.json").read_text())
    snapshot = {"board": data["board"], "lens_model": "fisheye",
                "capture_ids": [v["name"] for v in data["observations"]],
                "observations": data["observations"]}
    result = fit_snapshot(snapshot, assess_stability=True)
    assert result["diagnostics"]["ill_conditioned_views"] == ["a80b11f69596"]
    readiness = result["diagnostics"]["readiness"]
    assert readiness["worst_shift_px"] is not None
    assert "a80b11f69596" not in {view["omitted_capture"] for view in readiness["views"]}
    # Why: its right-eye corners lie past 90 deg, where the model cannot be inverted. Before,
    # every final fit (stability included) failed here and re-requested tilt views in a loop.
    # Handed every view, the assessment names it instead of failing.
    model = Calibration.from_dict(result["model"])
    board = BoardConfig(**data["board"])
    views = [Observation.from_dict(v) for v in data["observations"]]
    from stereo_calibration import readiness
    assert not readiness.invertible(views[28], model) and views[28].name == "a80b11f69596"
    refits = []

    def refit(subset, board, lens_model):  # Real refits are covered above; record inputs.
        refits.append([o.name for o in subset])
        return model, {}

    original = readiness.fit
    readiness.fit = refit
    try:
        named = assess_readiness(views, board, model)
    finally:
        readiness.fit = original
    assert named["unassessable_views"] == ["a80b11f69596"]
    assert named["worst_shift_px"] < 1e-9 and len(refits) == 29
    # It is never the omitted view, but every refit still includes it with the others.
    assert all(len(names) == 29 and "a80b11f69596" in names for names in refits)


def test_a_complete_session_goes_on_to_its_final_fit(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from stereo_calibration.guidance import TRAINING_GOALS

    board, views = recorded()
    session = Session.create(tmp_path / "complete", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    controller = Controller(session=session)
    try:
        model, diagnostics = fit(views, board)
        provisional = Future()
        provisional.set_result({"capture_ids": [], "model": model.to_dict(),
                                "diagnostics": diagnostics})
        started = []
        monkeypatch.setattr(controller, "refresh_progress", lambda: setattr(
            controller, "done_goals", {g.key for g in TRAINING_GOALS}))
        monkeypatch.setattr(controller, "start_fit", lambda final: started.append(final))
        controller.fit_future, controller.final_fit, controller.fit_started = provisional, False, 0.0
        controller.check_fit()
        assert started == [True]  # Nothing left to capture: the final fit starts by itself.
    finally:
        controller.close()


def test_exported_models_load_back_with_their_qualified_domain(tmp_path):
    from stereo_calibration.artifacts import load_intrinsic, load_stereo
    from stereo_calibration.calibration import export
    from stereo_calibration.lenses import check_lens

    board, views = recorded(15)
    model, _ = fit(views, board)
    # Qualified short of 90 deg, and the left polynomial folds beyond it: the case that
    # made the app's own exports unloadable.
    assert model.qualified_deg[0] < 90
    with pytest.raises(ValueError, match="folds"):
        check_lens(model.K1, model.D1, model.image_size, "fisheye")
    export(model, tmp_path)
    loaded = load_stereo(tmp_path / "stereo_params.npz")
    assert loaded.qualified_deg == pytest.approx(model.qualified_deg)
    left = load_intrinsic(tmp_path / "left_fisheye.npz")
    assert left.qualified_deg == pytest.approx(model.qualified_deg[0])
    # Supplied as explicit intrinsics, each keeps its own domain.
    right = load_intrinsic(tmp_path / "right_fisheye.npz")
    supplied = [(v.K, v.D, v.rms, v.qualified_deg) for v in (left, right)]
    refit, _ = fit(views, board, intrinsics=supplied)
    assert refit.qualified_deg is not None


def test_a_capture_the_current_model_cannot_undistort_never_stops_a_session(tmp_path):
    board, views = recorded(34)
    session = Session.create(tmp_path / "pending", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views[:20]):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.new_round(["corner-lower-right"], reason="Check failed twice.",
                      trigger={"kind": "region", "region": "check-lower-right"})
    for i, view in enumerate(views[20:], start=20):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    model, _ = fit(views, board)
    path = session.path
    session.close()
    controller = Controller(session=Session(path))
    try:
        controller.model = model
        controller.refresh_progress()  # View 22 (lower right rim) cannot be undistorted.
        assert controller.session.data["training_request"]["trigger"]["region"] == "check-lower-right"
    finally:
        controller.close()


def test_a_failed_background_fit_keeps_capture_paused_and_the_request(tmp_path):
    from concurrent.futures import Future

    board, views = recorded()
    session = Session.create(tmp_path / "paused", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.new_round(["tilt-left", "tilt-top", "near"],
                      reason="The fit needs better pose support: earlier failure")
    path = session.path
    session.close()
    controller = Controller(session=Session(path))
    try:
        assert controller.paused  # A reopened session starts paused.
        request = dict(controller.session.data["training_request"])
        events = len(controller.session.data["events"])
        failed = Future()
        failed.set_exception(ValueError("Distortion mapping folds"))
        controller.fit_future, controller.final_fit, controller.fit_started = failed, False, 0.0
        controller.fit_background = True  # As started by seed_fit on reopening.
        controller.check_fit()
        assert controller.paused  # Not resumed behind the operator's back.
        assert controller.session.data["training_request"] == request  # Earlier views still count.
        assert len(controller.session.data["events"]) == events  # No new round per failure.
    finally:
        controller.close()


def test_a_used_view_the_model_cannot_undistort_is_set_aside_and_refitted():
    from stereo_calibration import calibration

    board, views = recorded()
    real = calibration.invertible
    unreachable = views[3].name  # Stand-in for a view with a corner past 90 deg.
    calls = []

    def invertible(observation, model):
        calls.append(observation.name)
        return observation.name != unreachable and real(observation, model)

    calibration.invertible = invertible
    try:
        _, diagnostics = fit(views, board)
    finally:
        calibration.invertible = real
    assert diagnostics["ill_conditioned_views"] == [RIM_VIEW, unreachable]
    assert diagnostics["training_pairs"] == 18 and calls


def test_stability_never_reads_unassessed_views_as_a_full_pass():
    from stereo_calibration import readiness

    board, views = recorded()
    model, _ = fit(views, board)
    views = [v for v in views if v.name != RIM_VIEW]  # As fit_snapshot passes: views used.
    original_fit, original_invertible = readiness.fit, readiness.invertible
    readiness.fit = lambda subset, board, lens_model: (model, {})
    readiness.invertible = lambda observation, model: observation.name != views[4].name
    try:
        result = readiness.assess_readiness(views, board, model)
    finally:
        readiness.fit, readiness.invertible = original_fit, original_invertible
    assert result["unassessable_views"] == [views[4].name]
    assert "could not be assessed" in result["reason"] and views[4].name in result["reason"]


def test_check_circles_beyond_the_lens_range_move_inward_per_candidate(tmp_path):
    from stereo_calibration.guidance import VALIDATION_GOALS, validation_goals
    from stereo_calibration.session import fit_snapshot

    board, views = recorded()
    session = Session.create(tmp_path / "checks", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot(), assess_stability=False))
    candidate = session.candidate
    model = Calibration.from_dict(candidate["model"])
    moved = candidate["region_targets"]
    assert "check-lower-right" in moved and "check-centre" not in moved
    width, height = model.image_size
    goals = {g.key: g for g in validation_goals(candidate)}
    for goal in VALIDATION_GOALS:
        target = goals[goal.key].target
        pixel = np.array([[[target[0] * width, target[1] * height]]])
        angle = math.degrees(math.atan(np.linalg.norm(
            cv2.fisheye.undistortPoints(pixel, model.K1, model.D1))))
        assert angle <= CORNER_TARGET_DEG + 0.5  # Inside the image circle with margin.
        if goal.key in moved:
            assert abs(angle - CORNER_TARGET_DEG) < 0.5 and target != goal.target
        else:
            assert target == goal.target
    # Saved with the candidate: older candidates (no region_targets) keep the original circles.
    assert validation_goals({**candidate, "region_targets": {}})[:9] == VALIDATION_GOALS
    session.close()


def test_an_early_model_never_blocks_the_edge_views_that_would_extend_it(tmp_path):
    from stereo_calibration.calibration import wide_angle_counts
    from stereo_calibration.guidance import describe

    board, views = recorded(34)
    central = [views[i] for i in (0, 1, 3, 4, 5, 6, 8, 10)]
    early, _ = fit(central, board)
    assert max(early.qualified_deg) < 60  # Central data only.
    for index in (11, 19, 27):  # Upper-left, right and lower-left edge views.
        with pytest.raises(ValueError):  # The early model cannot undistort them...
            from stereo_calibration.lenses import normalized_points
            normalized_points(views[index].left_points, early.K1, early.D1)
        pose = describe(views[index], board, early)  # ...but the board is still placed.
        plain = describe(views[index], board)
        assert pose is not None and pose["model_pose"] is False
        assert (pose["x"], pose["y"]) == pytest.approx((plain["x"], plain["y"]))
        # Corners it can measure are counted; the others wait for a refit.
        counts = wide_angle_counts(views[index].left_points, early.K1, early.D1, (1920, 1200))
        assert all(0 <= value <= len(views[index].left_points) for value in counts.values())
    assert describe(views[0], board, early)["model_pose"] is True

    session = Session.create(tmp_path / "refit", board, CameraConfig(0, 3840, 1200))
    frame = np.zeros((1200, 3840, 3), np.uint8)
    for i, view in enumerate(central):
        session.append(frame, view, role="training", frame_id=i, goals=[],
                       signature=describe(view, board, early), quality=[])
    controller = Controller(session=session)
    try:
        controller.model = early
        controller.seed_attempt = tuple(c["id"] for c in session.captures("training"))
        assert not controller.provisional_refit_due()
        session.append(frame, views[19], role="training", frame_id=50, goals=[],
                       signature=describe(views[19], board, early), quality=[])
        assert controller.provisional_refit_due()  # A capture beyond the model.
        controller.seed_attempt = tuple(c["id"] for c in session.captures("training"))
        for i in range(3):
            session.append(frame, views[i], role="training", frame_id=60 + i, goals=[],
                           signature=describe(views[i], board, early), quality=[])
        assert not controller.provisional_refit_due()
        session.append(frame, views[4], role="training", frame_id=70, goals=[],
                       signature=describe(views[4], board, early), quality=[])
        assert controller.provisional_refit_due()  # Every 4 new captures.
    finally:
        controller.close()


def test_edge_highlights_are_drawn_beyond_an_early_models_range():
    from stereo_calibration.guide_overlay import projected_edges

    board, views = recorded(34)
    early, _ = fit([views[i] for i in (0, 1, 3, 4, 5, 6, 8, 10)], board)
    for index in (11, 19, 27):
        edges = projected_edges(views[index], board, early)
        assert set(edges) == {"left", "right"}  # Both eyes, from the image alone.
        assert edges["left"].keys() == projected_edges(views[index], board).get("left", {}).keys()
    assert projected_edges(views[0], board, early)  # Covered views still use the model.
