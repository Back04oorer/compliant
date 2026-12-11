"""Work-surface training and checks: depth is constrained where measurements are made."""

import cv2
import numpy as np
import pytest
from synthetic import observations, regional_observations

from stereo_calibration.calibration import Calibration
from stereo_calibration.camera import Frame
from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.guidance import (
    RESTING_MOTION_PX,
    SURFACE_MIN_VIEWS,
    SURFACE_SPACING,
    SURFACE_VIEWS,
    TRAINING_GOALS,
    VALIDATION_GOALS,
    Hold,
    achieved,
    capture_ready,
    describe,
    live_adjustment,
    surface_check_targets,
    surface_goal,
    surface_spaced,
    validation_goals,
)
from stereo_calibration.observations import Detector, Observation
from stereo_calibration.physical import plane_offset, surface_plane, work_surface
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.session import Session, fit_snapshot

SURFACE = next(g for g in TRAINING_GOALS if g.key == "surface")
TILT_DEG = 10.0  # The camera views the surface obliquely.
DISTANCE = 600.0  # Along the optical axis, at the image centre.


def known_model(K, D, R, T):
    T = T.reshape(3, 1)
    return Calibration((1280, 720), K, D.reshape(-1, 1), K, D.reshape(-1, 1), R, T,
                       *horizontal_rectification(K, D, K, D, (1280, 720), R, T), (0, 0, 0))


def surface_frame():
    """Board frame on the surface: its z axis is the surface normal, pointing away."""
    return cv2.Rodrigues(np.array([np.radians(TILT_DEG), 0.0, 0.0]))[0]


def on_surface(board, K, D, R, T, target, *, roll=0.0, raise_mm=0.0, prop=None, name="s"):
    """A known stereo view of the board resting on the surface, centred on ``target``.

    ``raise_mm`` lifts it toward the cameras; ``prop`` = (axis, degrees) raises one edge.
    """
    obj = board.create().getChessboardCorners().astype(np.float64)
    centre = np.array([board.columns * board.square_mm / 2, board.rows * board.square_mm / 2, 0])
    plane = surface_frame()
    normal = plane @ [0, 0, 1.0]
    anchor = np.array([0, 0, DISTANCE])
    ray = np.r_[cv2.fisheye.undistortPoints(
        np.array([[[target[0] * 1280, target[1] * 720]]]), K, D).reshape(2), 1.0]
    hit = ray * (normal @ anchor) / (normal @ ray) - normal * raise_mm
    local = cv2.Rodrigues(np.array([0, 0, roll]))[0]
    if prop:
        local = local @ cv2.Rodrigues(np.radians(prop[1]) * np.eye(3)[prop[0]])[0]
    rotation = plane @ local
    r = cv2.Rodrigues(rotation)[0]
    t = hit - rotation @ centre
    left = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3), r, t, K, D)[0].reshape(-1, 2)
    rr = cv2.Rodrigues(R @ rotation)[0]
    right = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3), rr, R @ t + T, K, D)[0].reshape(-1, 2)
    ids = np.arange(len(obj), dtype=np.int32)
    return Observation(name, (1280, 720), ids, left, ids.copy(), right)


SPOTS = [(0.38, 0.4), (0.62, 0.4), (0.62, 0.62), (0.38, 0.62), (0.5, 0.5)]


def pose(x, y, length=240.0, **extra):
    """A flat resting pose signature at a normalized left-image centre."""
    return dict({"image_size": [1280, 720], "x": x, "y": y, "scale": 0.2,
                 "board_length_px": length, "skew_x": 0.0, "skew_y": 0.0, "roll": 0.0,
                 "tilt_x": None, "tilt_y": None}, **extra)


def test_surface_placements_are_spread_by_board_relative_spacing_and_checks_go_between():
    # No fixed spots and no target: the surface may be anywhere in the view.
    first = surface_goal(0, SURFACE_VIEWS)
    assert first.target is None and first.title == "Board on the table (1 of 5)"
    assert "anywhere on your work surface" in first.instruction
    later = surface_goal(2, SURFACE_VIEWS)
    assert later.target is None and "outside the grey rings" in later.instruction
    # Half the board's own length (240 px -> 120 px) from every earlier placement.
    rested = [pose(0.5, 0.5)]
    assert surface_spaced(pose(0.5 + 121 / 1280, 0.5), rested)
    assert not surface_spaced(pose(0.5 + 119 / 1280, 0.5), rested)
    assert not surface_spaced(pose(0.5, 0.5 + 100 / 720), rested)
    # Relative to the board, so the rule is the same at any distance.
    far = [pose(0.5, 0.5, length=120.0)]
    assert surface_spaced(pose(0.5 + 61 / 1280, 0.5), far)
    assert surface_spaced(pose(0.1, 0.1), [])
    # Signatures saved before the field: from the footprint area.
    old = {k: v for k, v in pose(0.5, 0.5).items() if k != "board_length_px"}
    assert surface_spaced(pose(0.9, 0.5), [old]) and not surface_spaced(pose(0.52, 0.5), [old])

    goal = surface_goal(1, SURFACE_VIEWS)
    close, apart = pose(0.55, 0.5), pose(0.7, 0.5)
    assert "surface" not in achieved(apart, 0.1)  # Only from the step, never inferred.
    assert capture_ready(apart, [], None, set(), None, validation=False, goal=goal,
                         placements=rested)
    assert not capture_ready(close, [], None, set(), None, validation=False, goal=goal,
                             placements=rested)
    assert not capture_ready(apart, [apart], None, set(), None, validation=False, goal=goal,
                             placements=rested)
    assert live_adjustment(goal, close, None, set(), placements=rested)["kind"] == "spread"
    assert live_adjustment(goal, apart, None, set(), placements=rested) == {"kind": "surface"}
    # Extra placements after a failed surface check need only be new: the surface may be full.
    full = [pose(0.3 + 0.05 * i, 0.3) for i in range(SURFACE_VIEWS)]
    turned = pose(0.3, 0.3, roll=0.6)
    assert capture_ready(turned, full, None, set(), None, validation=False, goal=goal,
                         placements=full)
    assert live_adjustment(goal, turned, None, set(), placements=full) == {"kind": "surface"}

    spots = [(0.5, 0.5), (0.22, 0.5), (0.78, 0.5), (0.5, 0.22), (0.5, 0.78)]
    targets = surface_check_targets(spots)
    # On the diagonals between the outer placements: half the offset in each direction.
    for target in targets:
        assert np.allclose(np.abs(np.subtract(target, 0.5)), [0.14, 0.14])
    assert surface_check_targets([(0.4, 0.5), (0.6, 0.5)]) == [(0.5, 0.5)] * 2
    assert surface_check_targets([]) == []
    candidate = {"check_targets": {"check-surface-1": [0.5, 0.3], "check-surface-2": [0.5, 0.7]}}
    goals = validation_goals(candidate)
    assert [g.key for g in goals[len(VALIDATION_GOALS):]] == ["check-surface-1", "check-surface-2"]
    assert goals[-1].target == (0.5, 0.7) and validation_goals({}) == VALIDATION_GOALS


def test_board_length_comes_from_the_whole_board_even_when_partly_hidden():
    board = BoardConfig()
    pattern = board.create().generateImage((440, 320))  # 440 x ~314 px printed area.

    def view(scale, hide=0.0):
        size = (int(440 * scale), int(320 * scale))
        eye = np.full((720, 1280), 255, dtype=np.uint8)
        image = cv2.resize(pattern, size, interpolation=cv2.INTER_AREA)
        eye[200:200 + size[1], 300:300 + size[0]] = image
        if hide:
            eye[200:200 + size[1], 300:300 + int(size[0] * hide)] = 255  # A rod over one end.
        frame = cv2.cvtColor(np.hstack([eye, eye]), cv2.COLOR_GRAY2BGR)
        observation, _ = Detector(board).observe(frame)
        return describe(observation, board)

    full, half, hidden = view(1.0), view(0.5), view(1.0, hide=0.35)
    assert abs(full["board_length_px"] - 440) < 12
    assert abs(half["board_length_px"] - 220) < 8
    assert abs(hidden["board_length_px"] - full["board_length_px"]) < 12
    assert SURFACE_SPACING == 0.5


def test_a_surface_away_from_the_image_centre_needs_no_unreachable_spot():
    # 5 Nov local rig: the table fills the upper half of the view; below y 0.55 are the
    # table edge, a camera rod and robot mounts. These are that session's placements.
    rig = [pose(0.50, 0.40), pose(0.36, 0.30), pose(0.64, 0.31), pose(0.50, 0.23)]
    goal = surface_goal(len(rig), SURFACE_VIEWS)
    upper_left = pose(0.25, 0.12)
    assert upper_left["y"] < 0.55
    assert capture_ready(upper_left, rig, None, set(), None, validation=False, goal=goal,
                         placements=rig)
    # A surface only in one corner of the image (no centre) completes the same way.
    corner = [pose(0.12, 0.12), pose(0.32, 0.12), pose(0.12, 0.42), pose(0.32, 0.42)]
    assert all(surface_spaced(p, corner[:i]) for i, p in enumerate(corner))
    assert surface_spaced(pose(0.22, 0.27), corner)


def test_only_a_board_resting_still_is_saved():
    board, _, K, D, R, T = observations(1)
    view = on_surface(board, K, D, R, T, (0.5, 0.5))
    frame, quality = np.zeros((720, 2560, 3), np.uint8), [{"sharpness": 1.0}] * 2

    rng = np.random.default_rng(1)

    def run(shift, noise=0.0):
        hold, best = Hold(), None
        for i in range(8):
            offset = shift * (i % 2)
            moved = Observation(
                view.name, view.image_size,
                view.left_ids, view.left_points + offset + rng.normal(0, noise, view.left_points.shape),
                view.right_ids, view.right_points + offset + rng.normal(0, noise, view.right_points.shape))
            _, best = hold.update(moved, 0.25 * i, frame, quality, resting=True)
            if best:
                return True
        return False

    # A resting board: single corners jitter (here up to about a pixel) but the board does not.
    assert run(0.0) and run(0.0, noise=0.3)
    assert not run(RESTING_MOTION_PX + 0.4)  # Held in the air: the whole board drifts.
    # The ordinary hand-held hold still tolerates that tremor.
    hold = Hold()
    for i in range(4):
        moved = Observation(view.name, view.image_size, view.left_ids, view.left_points + i % 2,
                            view.right_ids, view.right_points + i % 2)
        _, best = hold.update(moved, 0.25 * i, frame, quality)
    assert best


def test_surface_plane_distance_tilt_offsets_and_board_advice():
    board, _, K, D, R, T = observations(1)
    model = known_model(K, D, R, T)
    views = [on_surface(board, K, D, R, T, spot, roll=0.3 * i) for i, spot in enumerate(SPOTS)]
    plane = surface_plane(views, model, board)
    assert abs(plane["distance_mm"] - DISTANCE * np.cos(np.radians(TILT_DEG))) < 0.5
    assert abs(plane["tilt_deg"] - TILT_DEG) < 0.1 and plane["flatness_rms_mm"] < 0.05
    assert plane["views"] == 5
    raised = on_surface(board, K, D, R, T, (0.45, 0.55), raise_mm=40, name="lifted")
    assert abs(plane_offset(raised, model, board, plane) - 40) < 0.5
    assert abs(plane_offset(views[0], model, board, plane)) < 0.1
    assert plane["excluded_views"] == {}
    # A placement 150 mm above the table does not define the surface; it is named.
    lifted = on_surface(board, K, D, R, T, (0.5, 0.45), raise_mm=150, name="lifted")
    robust = surface_plane([*views, lifted], model, board)
    assert list(robust["excluded_views"]) == ["lifted"]
    assert abs(robust["excluded_views"]["lifted"] - 150) < 1 and robust["views"] == 5
    assert abs(robust["distance_mm"] - plane["distance_mm"]) < 0.01
    assert "1 placement was not resting on the surface (+150 mm)" in work_surface(
        robust, [], [], board)["message"]

    check = {"region": "check-surface-1", "passed": True, "surface_offset_mm": 0.2,
             "physical": {"scale_error_percent": 0.2, "length_median_abs_mm": 0.3}}
    summary = work_surface(plane, [check], [26.0, 31.0], board)
    assert not summary["warning"] and summary["smallest_square_px"] == 26.0
    assert "59.1 cm from the left camera" in summary["message"]
    assert "enough for reliable detection" in summary["message"]
    big = dict(check, physical={"scale_error_percent": -1.4, "length_median_abs_mm": 1.0})
    small = work_surface(plane, [big], [12.0], board)
    assert small["warning"] and "-1.40%" in small["message"] and "above ±1%" in small["message"]
    assert "Within the ±1% guide" in summary["message"]
    assert f"squares of at least {board.square_mm * 20 / 12:.0f} mm" in small["message"]
    assert surface_plane([], model, board) is None and work_surface(None, [], [], board) is None
    # What the placements covered is stated, and so is an operator's "no room for more".
    square = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]
    covered = work_surface(plane, [check], [26.0], board, square, ended=4)
    assert abs(covered["placement_coverage_percent"] - 4.0) < 1e-6 and covered["ended_after"] == 4
    assert "span 4% of the view" in covered["message"]
    assert "accuracy elsewhere on the surface was not measured" in covered["message"]
    assert "ended after 4 placements" in covered["message"]
    assert "span" not in summary["message"] and summary["ended_after"] is None


def test_surface_checks_are_required_placed_between_spots_and_must_lie_on_the_surface(tmp_path):
    board, training, K, D, R, T = observations(16)
    training += regional_observations(board, K, D, R, T)
    session = Session.create(tmp_path / "surface", board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for i, view in enumerate(training):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    for i, spot in enumerate(SPOTS):
        view = on_surface(board, K, D, R, T, spot, roll=0.3 * i, name=f"flat-{i}")
        session.append(frame, view, role="training", frame_id=100 + i, goals=["surface"],
                       signature=describe(view, board), quality=[{"square_px": 27.0}] * 2)
    lifted = on_surface(board, K, D, R, T, (0.5, 0.45), raise_mm=150, name="lifted")
    session.append(frame, lifted, role="training", frame_id=200, goals=["surface"],
                   signature=describe(lifted, board), quality=[{"square_px": 34.0}] * 2)
    session.accept_fit(fit_snapshot(session.training_snapshot(), assess_stability=False))
    candidate = session.candidate
    assert candidate["verification_policy"] == "regional_retries_v5_surface"
    assert list(candidate["check_targets"]) == ["check-surface-1", "check-surface-2"]
    assert candidate["required_fresh_goals"][-2:] == ["check-surface-1", "check-surface-2"]
    fitted = Calibration.from_dict(candidate["model"])
    for key, target in candidate["check_targets"].items():
        # Between the training placements, not on top of one.
        assert min(np.hypot(target[0] - x, target[1] - y) for x, y in SPOTS) > 0.05
        lift = 60 if key.endswith("2") else 0
        view = on_surface(board, K, D, R, T, target, raise_mm=lift, name=key)
        session.append(frame, view, role="validation", frame_id=300, goals=[key],
                       signature=describe(view, board, fitted), quality=[{"square_px": 25.0}],
                       region=key)
    report = session.validate()
    regions = {r["key"]: r["status"] for r in report["regions"]}
    assert regions["check-surface-1"] == "passed"
    assert regions["check-surface-2"] == "failed"
    assert regions["check-centre"] == "missing"
    failed = next(v for v in report["validation_views"] if v["region"] == "check-surface-2")
    assert "not on the work surface" in failed["failed_checks"][-1]
    assert {i["kind"] for i in failed["issues"]} == {"position"}  # Recapture, not retraining.
    surface = report["work_surface"]
    assert abs(surface["distance_mm"] - DISTANCE * np.cos(np.radians(TILT_DEG))) < 2
    assert len(surface["checks"]) == 2 and surface["smallest_square_px"] == 25.0
    assert len(surface["excluded_views"]) == 1 and "not resting on the surface" in surface["message"]
    assert not report["passed"]
    # Older candidates without surface views keep exactly the nine regions.
    assert validation_goals({"check_targets": {}}) == VALIDATION_GOALS
    session.close()


def surface_controller(tmp_path):
    board = BoardConfig()
    controller = Controller(board, CameraConfig(), output=tmp_path)
    pattern = board.create().generateImage((440, 320))  # About 440 px long: 220 px spacing.

    def placed(centre, jitter=0):
        eye = np.full((720, 1280), 255, dtype=np.uint8)
        x0, y0 = int(centre[0] * 1280) - 220 + jitter, int(centre[1] * 720) - 160
        eye[y0:y0 + 320, x0:x0 + 440] = pattern
        return cv2.cvtColor(np.hstack([eye, eye]), cv2.COLOR_GRAY2BGR)

    frame = 0

    def show(centre, times=6, jitter=False):
        nonlocal frame
        for i in range(times):
            frame += 1
            controller.process(Frame(frame, frame * 0.5, placed(centre, jitter=i % 2 if jitter else 0)))
        controller.publish()
        return controller.state()

    controller.process(Frame(0, 0, placed((0.5, 0.5))))
    controller._command("start", {})
    return controller, show


def test_guide_starts_with_resting_placements_spread_anywhere(tmp_path, monkeypatch):
    monkeypatch.setattr("stereo_calibration.controller.SURFACE_REQUIRED", {"surface": 3})
    controller, show = surface_controller(tmp_path)
    try:
        # The first placement goes anywhere: off-centre here, as on a table that does not
        # reach the middle of the view.
        state = show((0.3, 0.3), 1)
        assert state["goal"]["title"] == "Board on the table (1 of 3)"
        assert state["goal"]["target"] is None
        state = show((0.3, 0.3))
        captures = controller.session.captures("training")
        assert len(captures) == 1 and captures[0]["goals"][0] == "surface"
        assert controller.reference_scale is None  # Not a hand-held "near" anchor.
        assert state["surface_placements"] == [[captures[0]["signature"]["x"],
                                                captures[0]["signature"]["y"]]]
        assert state["goal"]["title"] == "Board on the table (2 of 3)"
        assert [round(r) for r in controller.placement_rings()] == [220]
        # Inside the first placement's ring: told to spread out, nothing saved.
        state = show((0.4, 0.3))
        assert state["adjustment"]["kind"] == "spread"
        assert "grey rings" in controller.message
        assert len(controller.session.captures("training")) == 1
        # Clear of the ring but held by hand (a pixel of tremor): not saved.
        show((0.7, 0.3), 8, jitter=True)
        assert len(controller.session.captures("training")) == 1
        # Resting: saved, in whatever direction the surface extends.
        state = show((0.7, 0.3))
        assert len(controller.session.captures("training")) == 2
        assert state["goal"]["title"] == "Board on the table (3 of 3)"
        assert not state["surface_full_allowed"]  # Only from SURFACE_MIN_VIEWS placements.
        state = show((0.5, 0.7))
        assert len(controller.session.captures("training")) == 3
        assert state["goal"]["kind"] != "surface" and "surface" in controller.done_goals
        assert state["surface_coverage"]["surface"] == {"views": 3, "required": 3}
        assert controller.placement_rings() == []
    finally:
        controller.close()


def test_no_room_for_more_ends_the_step_after_three_placements(tmp_path):
    controller, show = surface_controller(tmp_path)
    try:
        for centre in [(0.3, 0.3), (0.7, 0.3)]:
            state = show(centre)
        assert len(controller.session.captures("training")) == 2
        assert not state["surface_full_allowed"]
        with pytest.raises(ValueError, match="3 resting placements"):
            controller._command("surface_full", {})
        state = show((0.5, 0.7))
        assert state["goal"]["kind"] == "surface" and state["surface_full_allowed"]
        assert SURFACE_MIN_VIEWS == 3
        controller._command("surface_full", {})
        controller.publish()
        state = controller.state()
        assert state["goal"]["kind"] != "surface" and "surface" in controller.done_goals
        assert state["surface_coverage"]["surface"] == {"views": 3, "required": 3}
        assert state["surface_ended"] == 3 and not state["surface_full_allowed"]
        events = [e for e in controller.session.data["events"] if e["event"] == "surface_full"]
        assert [e["placements"] for e in events] == [3]
        path = controller.session.path
    finally:
        controller.close()
    # Reopening keeps the operator's statement; it is not a pass of anything.
    resumed = Controller(session=Session(path))
    try:
        assert "surface" in resumed.done_goals and resumed.surface_required("surface") == 3
    finally:
        resumed.close()
    # Undoing a placement reopens the step.
    session = Session(path)
    session.undo()
    reopened = Controller(session=session)
    try:
        assert reopened.next_goal.kind == "surface"
        assert reopened.next_goal.title == "Board on the table (3 of 3)"
    finally:
        reopened.close()


def test_saved_placements_keep_counting_under_the_spacing_rule(tmp_path):
    # The 5 Nov local session's four placements, saved under the fixed-spot guide: middle
    # and top are closer than the spacing now asks. The step resumes needing one more.
    board = BoardConfig()
    pattern = board.create().generateImage((440, 320))
    detector = Detector(board)
    session = Session.create(tmp_path / "old", board, CameraConfig())
    centres = [(0.50, 0.40), (0.36, 0.30), (0.64, 0.31), (0.50, 0.23)]
    for i, (x, y) in enumerate(centres):
        eye = np.full((720, 1280), 255, dtype=np.uint8)
        x0, y0 = int(x * 1280) - 220, int(y * 720) - 160
        eye[y0:y0 + 320, x0:x0 + 440] = pattern
        frame = cv2.cvtColor(np.hstack([eye, eye]), cv2.COLOR_GRAY2BGR)
        observation, _ = detector.observe(frame)
        session.append(frame, observation, role="training", frame_id=i, goals=["surface"],
                       signature=describe(observation, board), quality=[])
    assert not surface_spaced(describe(observation, board), [
        describe(Observation.from_dict(session.captures("training")[0]["observation"]), board)])
    resumed = Controller(session=session)
    try:
        assert resumed.surface_counts["surface"] == 4
        assert resumed.next_goal.title == "Board on the table (5 of 5)"
        assert len(resumed.placement_rings()) == 4 and resumed.surface_full_allowed()
    finally:
        resumed.close()
