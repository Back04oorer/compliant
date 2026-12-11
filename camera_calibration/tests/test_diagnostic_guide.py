import copy
import json

import cv2
import numpy as np
import pytest
from synthetic import observations

from stereo_calibration.calibration import Calibration
from stereo_calibration.camera import Frame
from stereo_calibration.config import CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.diagnostic_guide import DiagnosticGuide
from stereo_calibration.guidance import describe
from stereo_calibration.lenses import project_points
from stereo_calibration.observations import Observation
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.session import Session
from stereo_calibration.validation import view_metrics


def setup(lens_model='fisheye'):
    board, views, K, D, R, T = observations(2, lens_model=lens_model)
    T = T.reshape(3, 1)
    model = Calibration(views[0].image_size, K, D, K, D, R, T,
                        *horizontal_rectification(K, D, K, D, views[0].image_size, R, T,
                                                  lens_model=lens_model), (0, 0, 0), lens_model)
    # Partial, unequal sets; no requirement for the full pattern.
    for v in views:
        v.left_ids, v.left_points = v.left_ids[2:], v.left_points[2:]
        v.right_ids, v.right_points = v.right_ids[:-3], v.right_points[:-3]
    captures = [{'id': str(i), 'region': f'check-{region}', 'observation': v.to_dict()}
                for i, (region, v) in enumerate(zip(['upper-left', 'lower-right'], views))]
    return board, views, model, captures


def rotated(view, board, model, angle=90, tilt=0):
    sig = describe(view, board, model)
    old = np.array(sig['rotation_camera'])
    centre = board.create().getChessboardCorners().mean(axis=0)
    position = old @ centre + np.array(sig['translation_camera_m']) * 1000
    rotation = old @ cv2.Rodrigues(np.array([0., 0., np.radians(angle)]))[0]
    rotation = cv2.Rodrigues(np.array([np.radians(tilt), 0., 0.]))[0] @ rotation
    translation = position - rotation @ centre
    obj = board.create().getChessboardCorners()
    result = copy.deepcopy(view)
    for eye, r, t, K, D in [
        ('left', rotation, translation, model.K1, model.D1),
        ('right', model.R @ rotation, model.R @ translation + model.T.ravel(), model.K2, model.D2),
    ]:
        pts = project_points(obj[getattr(result, eye + '_ids')], cv2.Rodrigues(r)[0], t,
                             K, D, lens_model=model.lens_model)[0].reshape(-1, 2)
        setattr(result, eye + '_points', pts)
    return result


def update(guide, view, timestamp):
    return guide.update(view, describe(view, guide.board, guide.model),
                        Frame(round(timestamp * 100), timestamp, np.zeros((2, 4, 3), np.uint8)),
                        [{'sharpness': 1.}, {'sharpness': 1.}])


@pytest.mark.parametrize('lens_model', ['fisheye', 'pinhole'])
def test_four_holds_use_existing_hints_and_keep_failed_alignment(lens_model):
    board, views, model, captures = setup(lens_model)
    guide = DiagnosticGuide(board, model, captures)
    original = copy.deepcopy(captures)
    update(guide, views[0], 0)
    assert not guide.started and guide.hold.started is None
    guide.start()
    t = 1.
    for index, view in enumerate([views[0], rotated(views[0], board, model),
                                  views[1], rotated(views[1], board, model, -90)]):
        view.right_points[:, 1] += 3  # Consistently failing stereo still gets recorded.
        assert not view_metrics(view, model, board)['passed']
        for offset in np.arange(0, 8.5, .5):
            state = update(guide, view, t + offset)
            if offset < 3:
                assert not state['sampled']
        assert guide.pending and guide.index == index
        event = guide.finish_frame()  # Simulate successful frame persistence.
        assert len(event['frame_ids']) >= 5 and event['sample_seconds'] >= 5
        assert event['verification_credit'] is False
        assert guide.index == index + 1
        t += 10
    assert guide.state()['done'] and not guide.active
    assert captures == original
    assert len(guide.completed) == 4


def test_stability_loss_missing_corners_gaps_and_duplicate_times_restart_hold():
    board, views, model, captures = setup()
    guide = DiagnosticGuide(board, model, captures)
    guide.start()
    for t in np.arange(0, 5, .5):
        update(guide, views[0], t)
    assert guide.samples
    moved = copy.deepcopy(views[0])
    moved.left_points += [12, 0]
    moved.right_points += [12, 0]
    update(guide, moved, 5.)
    assert guide.samples == [] and guide.progress == 0
    update(guide, moved, 5.)
    assert guide.hold.started is None
    update(guide, moved, 6.)
    update(guide, moved, 8.)
    assert guide.progress == 0
    empty = Observation('empty', model.image_size, np.array([], np.int32), np.empty((0, 2)),
                        np.array([], np.int32), np.empty((0, 2)))
    state = update(guide, empty, 8.1)
    assert state['counts']['shared'] == 0 and state['sample_count'] == 0
    assert '0/12' in state['message'] and guide.hold.started is None
    update(guide, views[0], 9.)
    guide.interrupt('Camera or detector stopped')
    assert guide.hold.started is None and guide.samples == []
    assert guide.message == 'Camera or detector stopped'


def test_rotated_hold_requires_quarter_turn_and_same_plane():
    board, views, model, captures = setup()
    guide = DiagnosticGuide(board, model, captures)
    guide.start()
    for t in np.arange(0, 8.5, .5):
        update(guide, views[0], t)
    guide.finish_frame()
    update(guide, views[0], 10)
    assert guide.adjustment['kind'] == 'roll' and guide.hold.started is None
    update(guide, rotated(views[0], board, model, 180), 11)
    assert guide.adjustment['kind'] == 'roll'
    update(guide, rotated(views[0], board, model, 90, 25), 12)
    assert guide.hold.started is None and 'tilt' in guide.message
    update(guide, rotated(views[0], board, model, 90), 13)
    assert guide.adjustment['kind'] == 'ready'
    guide.stop()
    update(guide, views[0], 30)
    assert not guide.active and not guide.state()['done']
    with pytest.raises(ValueError, match='already'):
        guide.start()


def test_missing_reference_is_explicit():
    board, _, model, captures = setup()
    with pytest.raises(ValueError, match='lower-right'):
        DiagnosticGuide(board, model, captures[:1])


@pytest.mark.parametrize('storage_failure', [False, True])
def test_controller_waits_for_begin_logs_labels_and_never_changes_candidate(
    tmp_path, monkeypatch, storage_failure,
):
    board, views, model, captures = setup()
    session = Session.create(tmp_path / 'session', board, CameraConfig())
    session.accept_fit({'capture_ids': [], 'model': model.to_dict(),
                        'diagnostics': {'readiness': {'passed': False, 'score': 0.}}})
    for c in captures:
        c.update(role='validation', candidate=session.candidate['id'], undone=False)
    session.data['captures'] = captures
    session.save()
    original = (session.path / 'session.json').read_bytes()
    candidate_path = session.path / 'results' / session.candidate['id'] / 'candidate.json'
    original_candidate = candidate_path.read_bytes()
    controller = Controller(session=session, inspection_log=tmp_path / 'inspection',
                            inspection_images=True, diagnostic_guide=True)
    selected = [views[0]]
    calls = []

    def detect(frame, swap=False, *, full=True):
        calls.append((swap, full))
        return copy.deepcopy(selected[0]), [{'sharpness': 1.}, {'sharpness': 1.}]

    monkeypatch.setattr(controller.detector, 'observe', detect)
    # Rendering is independently covered; avoid repeated PNG/JPEG work in this lifecycle test.
    monkeypatch.setattr(controller.renderer, 'render', lambda *a, **kw: {'raw': b'preview'})
    frame = np.zeros((2, 4, 3), np.uint8)
    try:
        controller.process(Frame(0, 0., frame))
        assert controller.inspection_log.frames == 0
        assert controller.state()['diagnostic_guide']['stage'] == 'waiting'
        controller._command('diagnostic_start', {})
        if storage_failure:
            def fail_encode(*args, **kwargs):
                raise cv2.error('Diagnostic disk unavailable')
            monkeypatch.setattr(cv2, 'imencode', fail_encode)
            controller.process(Frame(100, 1., frame))
            controller.publish()
            assert not controller.state()['diagnostic_guide']['done']
            assert controller.state()['diagnostic_guide']['stage'] == 'stopped'
            assert controller.inspection_log.frames == 0
            assert not controller.inspection_log.active
            assert (session.path / 'session.json').read_bytes() == original
            assert candidate_path.read_bytes() == original_candidate
            return
        for index, view in enumerate([views[0], rotated(views[0], board, model),
                                     views[1], rotated(views[1], board, model)]):
            selected[0] = view
            for i in range(18):
                timestamp = 1 + index * 10 + i * .5
                controller.process(Frame(int(timestamp * 100), timestamp, frame))
        controller.publish()
        assert controller.state()['diagnostic_guide']['done']
        assert not controller.inspection_log.active
        assert all(full for _, full in calls)
        rows = [json.loads(line) for line in (tmp_path / 'inspection/readings.jsonl').read_text().splitlines()]
        events = [r for r in rows if r['type'] == 'diagnostic_pose_complete']
        assert len(events) == 4 and rows[-1]['type'] == 'end'
        recorded = {r['frame_id']: r for r in rows if r['type'] == 'frame'}
        for event in events:
            for key in event['frame_ids']:
                assert recorded[key]['diagnostic']['pose'] == event['pose']
                assert recorded[key]['diagnostic']['sampled']
                assert (tmp_path / 'inspection' / recorded[key]['raw_image']).is_file()
        assert (session.path / 'session.json').read_bytes() == original
        assert candidate_path.read_bytes() == original_candidate
    finally:
        controller.close()


def test_position_size_and_resolution_use_explicit_hints():
    board, views, model, captures = setup()
    guide = DiagnosticGuide(board, model, captures)
    guide.start()
    signature = describe(views[0], board, model)
    packet = Frame(0, 0., np.zeros((2, 4, 3), np.uint8))
    quality = [{'sharpness': 1.}, {'sharpness': 1.}]
    guide.update(views[0], dict(signature, x=signature['x'] + .1), packet, quality)
    assert guide.adjustment['kind'] == 'move' and guide.hold.started is None
    guide.update(views[0], dict(signature, scale=signature['scale'] / 2), packet, quality)
    assert guide.adjustment == {'kind': 'distance', 'direction': 'closer'}
    malformed = copy.deepcopy(views[0])
    malformed.image_size = (2560, 1440)
    guide.update(malformed, signature, packet, quality)
    assert 'resolution' in guide.message and guide.hold.started is None
