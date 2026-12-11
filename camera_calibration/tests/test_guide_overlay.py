"""Printed edge identity and readiness colours must track each actual camera image."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.guidance import TRAINING_GOALS, describe
from stereo_calibration.guide_overlay import (
    ADJUST,
    READY,
    draw_guidance,
    projected_edges,
    turn_pose,
)
from stereo_calibration.observations import Observation
from stereo_calibration.preview import Preview


def upside_down_board(lens_model):
    board = BoardConfig()
    K = np.array([[500., 0, 640.], [0, 500., 360.], [0, 0, 1.]])
    D = np.array([-.02, .001, 0., 0.]) if lens_model == 'fisheye' else np.zeros(5)
    project = cv2.fisheye.projectPoints if lens_model == 'fisheye' else cv2.projectPoints
    r = np.array([0., 0., np.pi])
    w, h = board.columns * board.square_mm, board.rows * board.square_mm
    translations = [np.array([w / 2, h / 2, 700.]), np.array([w / 2 - 60, h / 2, 700.])]
    objects = board.create().getChessboardCorners().astype(float).reshape(1, -1, 3)
    pixels = [project(objects, r, t, K, D)[0].reshape(-1, 2) for t in translations]
    ids = np.arange(len(pixels[0]))
    view = Observation('rolled', (1280, 720), ids, pixels[0], ids.copy(), pixels[1])
    model = SimpleNamespace(K1=K, D1=D, K2=K, D2=D, lens_model=lens_model)
    expected = [project(np.array([[[w / 2, 0., 0.]]]), r, t, K, D)[0].reshape(2) for t in translations]
    return board, view, model, expected


@pytest.mark.parametrize('lens_model', ['pinhole', 'fisheye'])
def test_printed_top_edge_follows_upside_down_board_in_both_eyes(lens_model):
    board, view, model, expected = upside_down_board(lens_model)
    edges = projected_edges(view, board, model)
    for eye, actual in zip(('left', 'right'), expected):
        np.testing.assert_allclose(edges[eye]['top'][8], actual, atol=.01)
        assert edges[eye]['top'][:, 1].mean() > edges[eye]['bottom'][:, 1].mean()
        assert edges[eye]['left'][:, 0].mean() > edges[eye]['right'][:, 0].mean()


def test_only_requested_tilt_edge_is_red_then_green_and_distance_marks_all_edges():
    board, view, model, _ = upside_down_board('fisheye')
    goal = next(g for g in TRAINING_GOALS if g.key == 'tilt-top')
    paths = projected_edges(view, board, model)
    for adjustment, colour, selected in [
        ({'kind':'tilt', 'edge':'top'}, ADJUST, {'top'}),
        ({'kind':'ready'}, READY, {'top'}),
        ({'kind':'distance', 'direction':'closer'}, ADJUST, {'top', 'right', 'bottom', 'left'}),
    ]:
        images = [np.zeros((720, 1280, 3), np.uint8) for _ in range(2)]
        draw_guidance(images, view, board, model, adjustment, goal)
        for image, eye in zip(images, ('left', 'right')):
            for name, curve in paths[eye].items():
                x, y = np.rint(curve[8]).astype(int)
                np.testing.assert_array_equal(image[y, x], colour if name in selected else [0, 0, 0])


@pytest.mark.parametrize('edge', ['left', 'right', 'top', 'bottom'])
def test_preview_highlights_never_change_saved_pixels_or_observations(edge):
    board, view, model, _ = upside_down_board('pinhole')
    frame = np.zeros((720, 2560, 3), np.uint8)
    before = view.to_dict()
    goal = next(g for g in TRAINING_GOALS if g.key == f'tilt-{edge}')
    preview = Preview().render(frame, view, describe(view, board, model), goal,
                               CameraConfig(), model, board=board,
                               adjustment={'kind':'tilt', 'edge':edge})
    decoded = cv2.imdecode(np.frombuffer(preview['raw'], np.uint8), cv2.IMREAD_COLOR)
    assert decoded.any()
    assert not frame.any()
    assert view.to_dict() == before
    # The independent homography fallback also retains printed-edge identity.
    assert projected_edges(view, board)['left']['top'][:, 1].mean() > 360
    view.left_ids, view.left_points = view.left_ids[:3], view.left_points[:3]
    assert 'left' not in projected_edges(view, board, model)


@pytest.mark.parametrize('lens_model', ['pinhole', 'fisheye'])
@pytest.mark.parametrize('edge', ['left', 'right'])
def test_faint_turn_target_tracks_printed_edge_on_rolled_partial_board(lens_model, edge):
    board, view, model, _ = upside_down_board(lens_model)
    view.left_ids, view.left_points = view.left_ids[2:], view.left_points[2:]
    view.right_ids, view.right_points = view.right_ids[:-3], view.right_points[:-3]
    before = view.to_dict()
    original = projected_edges(view, board, model)
    target = projected_edges(view, board, model, turn_edge=edge)
    for eye in ('left', 'right'):
        assert np.isfinite(target[eye][edge]).all()
        assert np.linalg.norm(target[eye][edge] - original[eye][edge]) > 1
        assert (target[eye]['left'][:, 0].mean() > target[eye]['right'][:, 0].mean())
    w, h = board.columns * board.square_mm, board.rows * board.square_mm
    centre = np.array([w / 2, h / 2, 0.])
    midpoint = np.array([0. if edge == 'left' else w, h / 2, 0.])
    r, t = np.array([0., 0., np.pi]), np.array([w / 2, h / 2, 700.])
    rr, tt = turn_pose(r, t, centre, midpoint)
    assert (cv2.Rodrigues(rr)[0] @ midpoint + tt.ravel())[2] < 700
    np.testing.assert_allclose(cv2.Rodrigues(rr)[0] @ centre + tt.ravel(),
                               cv2.Rodrigues(r)[0] @ centre + t, atol=1e-10)
    assert view.to_dict() == before
    assert projected_edges(view, board, turn_edge=edge) == {}  # No invented depth without a model.
    assert projected_edges(view, board, model, turn_edge='top') == {}
    assert projected_edges(view, board, model, turn_edge='bottom') == {}
