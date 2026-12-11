"""Far-corner training goals: measured in both eyes, counted cumulatively, requested explicitly."""

import numpy as np
from synthetic import corner_views, observations, view_at

from stereo_calibration.calibration import Calibration
from stereo_calibration.config import CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.guidance import (
    CORNER_TARGETS,
    CORNER_VIEWS,
    TARGETED_CORNER_VIEWS,
    achieved,
    describe,
)
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.session import Session, fit_snapshot


def known_model(K, D, R, T):
    T = T.reshape(3, 1)
    return Calibration((1280, 720), K, D.reshape(-1, 1), K, D.reshape(-1, 1), R, T,
                       *horizontal_rectification(K, D, K, D, (1280, 720), R, T), (0, 0, 0))


def test_corner_goal_requires_wide_corners_in_both_eyes():
    board, _, K, D, R, T = observations(1)
    model = known_model(K, D, R, T)
    corner = view_at(board, K, D, R, T, CORNER_TARGETS["upper-left"])
    central = view_at(board, K, D, R, T, (0.5, 0.5))
    signature = describe(corner, board, model)
    assert signature["wide_corners"]["upper-left"] >= 6
    assert "corner-upper-left" in achieved(signature, None)
    assert signature["wide_corners"]["lower-right"] == 0
    assert not {k for k in achieved(describe(central, board, model), None) if k.startswith("corner-")}
    # Without a model the field angle is unknown; no corner credit is invented.
    assert describe(corner, board)["wide_corners"] is None
    # Corners hidden from the right eye cannot count, however wide the left view is.
    hidden = view_at(board, K, D, R, T, CORNER_TARGETS["upper-left"])
    # Keep every shared ID but place the right-eye corners near the image centre
    # (pose uses the left eye; only the wide-angle count reads the right eye).
    hidden.right_points = 0.2 * hidden.right_points + [520, 290]
    assert describe(hidden, board, model)["wide_corners"]["upper-left"] == 0
    assert "corner-upper-left" not in achieved(describe(hidden, board, model), None)


def test_session_without_corners_starts_corner_round_and_counts_views_cumulatively(tmp_path):
    board, training, K, D, R, T = observations()
    session = Session.create(tmp_path / "corners", board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for i, view in enumerate(training):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot(), assess_stability=False))
    session.phase("validating")
    controller = Controller(session=session)
    try:
        # No readiness evidence and no corner coverage: a round starts automatically on load.
        controller.publish()
        coverage = controller.state()["corner_coverage"]
        assert all(c["views"] < c["required"] == CORNER_VIEWS for c in coverage.values())
        assert controller.phase == "collecting"
        request = session.data["training_request"]
        assert {f"corner-{name}" for name in CORNER_TARGETS} <= set(request["goals"])
        assert "Far-corner coverage is incomplete" in request["reason"]
        assert controller.next_goal.key.startswith("corner-")
        views = corner_views(board, K, D, R, T, "upper-left", CORNER_VIEWS)
        for i, view in enumerate(views[:-1]):
            session.append(frame, view, role="training", frame_id=100 + i, goals=[],
                           signature=None, quality=[])
        controller.refresh_progress()
        assert controller.corner_counts["upper-left"] == CORNER_VIEWS - 1
        assert "corner-upper-left" not in controller.done_goals
        upper_left = next(g for g in controller.goals if g.key == "corner-upper-left")
        assert controller.goal_title(upper_left).endswith(f"{CORNER_VIEWS - 1}/{CORNER_VIEWS}")
        session.append(frame, views[-1], role="training", frame_id=200, goals=[],
                       signature=None, quality=[])
        controller.refresh_progress()
        assert controller.corner_counts["upper-left"] == CORNER_VIEWS
        assert "corner-upper-left" in controller.done_goals
        assert "corner-lower-right" not in controller.done_goals
        controller.publish()
        state = controller.state()
        assert state["corner_coverage"]["upper-left"]["views"] == CORNER_VIEWS
        # Corner views cannot be combined: at least the missing count per corner remains.
        missing = sum(max(0, CORNER_VIEWS - c["views"]) for c in state["corner_coverage"].values())
        assert state["progress"]["minimum_captures_remaining"] >= missing
    finally:
        controller.close()


def test_corner_view_covers_its_position_circle_and_unstable_corner_needs_new_views(tmp_path):
    board, training, K, D, R, T = observations()
    model = known_model(K, D, R, T)
    corner = view_at(board, K, D, R, T, CORNER_TARGETS["upper-right"])
    signature = describe(corner, board, model)
    # Its pattern centre is outside the upper-right circle, yet the area is covered.
    assert "corner-upper-right" in achieved(signature, None)
    assert "upper-right" in achieved(signature, None)
    assert "check-upper-right" not in achieved(signature, None, validation=True)

    session = Session.create(tmp_path / "stability", board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    views = list(training)
    for name in CORNER_TARGETS:
        views += corner_views(board, K, D, R, T, name, CORNER_VIEWS)
    for i, view in enumerate(views):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    result = fit_snapshot(session.training_snapshot(), assess_stability=False)
    result["diagnostics"]["readiness"] = {
        "passed": False, "score": .5, "suggested_goals": ["corner-lower-left"],
        "corner_stability_px": {"lower-left": .76}, "unstable_corners": ["lower-left"],
        "reason": "Far lower left corner: omitting one view moves its stereo alignment by up to 0.76 px."}
    session.accept_fit(result)
    controller = Controller(session=session)
    try:
        # Unstable corner: an automatic round asks only there, for new views.
        assert controller.phase == "collecting"
        request = session.data["training_request"]
        assert request["trigger"] == {"kind": "stability"}
        assert request["goals"] == ["corner-lower-left"]
        assert controller.corner_counts["lower-left"] >= CORNER_VIEWS
        assert request["corner_targets"] == {
            "lower-left": controller.corner_counts["lower-left"] + TARGETED_CORNER_VIEWS}
        assert controller.next_goal.key == "corner-lower-left"
        assert "corner-lower-left" not in controller.done_goals
        assert "corner-upper-left" in controller.done_goals
    finally:
        controller.close()


def test_readiness_reports_per_corner_alignment_stability():
    from stereo_calibration.calibration import fit
    from stereo_calibration.readiness import assess_readiness

    board, training, K, D, R, T = observations(8)
    views = training + corner_views(board, K, D, R, T, "lower-left", CORNER_VIEWS)
    model, _ = fit(views, board)
    report = assess_readiness(views, board, model)
    assert "lower-left" in report["corner_stability_px"]
    assert report["corner_stability_px"]["lower-left"] < 0.01  # Exact synthetic geometry.
    assert report["unstable_corners"] == []
    assert all("corner_alignment_p95_px" in row for row in report["views"] if "error" not in row)
