import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import observations, regional_observations

from stereo_calibration.calibration import fit
from stereo_calibration.config import CameraConfig
from stereo_calibration.guidance import (
    TRAINING_GOALS,
    VALIDATION_GOALS,
    achieved,
    capture_ready,
    describe,
    inside_target,
    position_radius,
)
from stereo_calibration.live_preview import LivePreview
from stereo_calibration.observations import Observation
from stereo_calibration.preview import Preview
from stereo_calibration.session import Session, fit_snapshot
from stereo_calibration.upgrade import upgrade_session
from stereo_calibration.validation import view_metrics


@pytest.mark.parametrize('size', [(1280, 720), (640, 360), (720, 1280), (1000, 1000)])
def test_circle_has_equal_pixel_tolerance_in_every_direction(size):
    radius = position_radius(size)
    centre = {'x': .5, 'y': .5, 'image_size': size}
    for angle in np.linspace(0, 2 * np.pi, 16):
        for fraction, expected in [(.99, True), (1.01, False)]:
            offset = fraction * radius * np.array([np.cos(angle), np.sin(angle)]) / size
            pose = dict(centre, x=.5 + offset[0], y=.5 + offset[1])
            assert inside_target(pose, (.5, .5)) == expected
    assert position_radius((1280, 720)) == 72


def test_both_preview_paths_draw_the_same_small_circle():
    camera = CameraConfig()
    frame = np.zeros((720, 2560, 3), np.uint8)
    empty = Observation('none', camera.eye_size, np.array([], dtype=int), np.empty((0, 2)),
                        np.array([], dtype=int), np.empty((0, 2)))
    centre = next(goal for goal in TRAINING_GOALS if goal.key == 'centre')
    rendered = Preview().render(frame, empty, None, centre, camera)['raw']
    measured = cv2.imdecode(np.frombuffer(rendered, np.uint8), cv2.IMREAD_COLOR)
    live = LivePreview().render(frame, camera, None, (.5, .5), 'raw')
    for image in [measured, live]:
        blue = image[:, :, 0].astype(int)
        red = image[:, :, 2].astype(int)
        y, x = np.where((blue > 80) & (blue > red + 50))
        # Preview is 800x450 per eye: the radius is 45 px, not an ellipse.
        assert abs(np.ptp(x) - 90) <= 5
        assert abs(np.ptp(y) - 90) <= 5
        assert x.max() < 800
    tilt = next(goal for goal in TRAINING_GOALS if goal.key == 'tilt-bottom')
    tilted = Preview().render(frame, empty, None, tilt, camera)['raw']
    assert not cv2.imdecode(np.frombuffer(tilted, np.uint8), cv2.IMREAD_COLOR).any()


def test_edge_tilt_is_valid_but_off_target_pose_cannot_capture():
    board, training, K, D, R, T = observations()
    model, _ = fit(training, board)
    pose = describe(regional_observations(board, K, D, R, T)[1], board, model)
    pose['tilt_x'] = 30.
    goal = next(g for g in TRAINING_GOALS if g.key == 'upper-left')
    assert 'upper-left' in achieved(pose, .2)
    assert capture_ready(pose, [], None, set(), .2, validation=False, goal=goal)
    centre = next(g for g in TRAINING_GOALS if g.key == 'centre')
    assert not capture_ready(pose, [], None, set(), .2, validation=False, goal=centre)
    assert capture_ready(pose, [pose], pose, set(), .2, validation=True,
                         goal=VALIDATION_GOALS[1], retry=True)
    assert not capture_ready(pose, [pose], pose, set(), .2, validation=True,
                             goal=VALIDATION_GOALS[0], retry=True)


def make_session(path):
    board, training, K, D, R, T = observations(9)
    session = Session.create(path, board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for view in training:
        session.append(frame, view, role='training', frame_id=0, goals=[], signature=None, quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot()))
    return session, frame, regional_observations(board, K, D, R, T)


def save_check(session, frame, view, region='check-centre'):
    return session.append(frame, copy.deepcopy(view), role='validation', frame_id=1,
                          goals=[region], signature=None, quality=[], region=region)


def test_newest_attempt_replaces_pass_or_failure_without_deleting_evidence(tmp_path):
    session, frame, regional = make_session(tmp_path / 'retry')
    try:
        bad = copy.deepcopy(regional[0])
        bad.right_points[:, 1] += 6
        first = save_check(session, frame, bad)
        initial = copy.deepcopy(session.data['captures'])
        report = session.validate()
        assert report['regions'][0]['status'] != 'passed'
        for _ in range(6):
            save_check(session, frame, bad)
        good = save_check(session, frame, regional[0])
        report = session.validate()
        assert report['regions'][0]['status'] == 'passed'
        assert report['regions'][0]['attempt'] == 8
        assert len(report['validation_views']) == 8
        assert sum(v['active'] for v in report['validation_views']) == 1
        assert not report['validation_views'][0]['passed']
        assert report['validation_views'][0]['superseded_by']
        assert session.data['captures'][:len(initial)] == initial
        assert (session.path / first['frame']).exists()
        assert good['retry_of'] == session.data['captures'][-2]['id']
        newest = save_check(session, frame, bad)
        report = session.validate()
        assert report['regions'][0]['status'] == 'failed'
        assert report['regions'][0]['capture_id'] == newest['id']
        assert report['validation_views'][-2]['evidence'] == 'replaced'
        assert not report['passed']
    finally:
        session.close()


def test_rectification_only_failure_is_actionable_and_zoom_invariant():
    board, training, *_ = observations()
    model, _ = fit(training, board)
    _, checks, *_ = observations(1, seed=19)
    # A subpixel shift can pass sensor RMS while exceeding the rectified median.
    checks[0].right_points[:, 1] += .8
    report = view_metrics(checks[0], model, board)
    assert report['geometry_passed']
    assert not report['vertical_diagnostic_passed']
    assert not report['passed']
    assert any(x['kind'] == 'rectification' and x['value'] >= x['limit'] for x in report['issues'])
    model.P1[:2] *= .001
    model.P2[:2] *= .001
    assert view_metrics(checks[0], model, board) == report


def test_upgrade_preserves_backup_excludes_wrong_target_and_requires_fresh_checks(tmp_path):
    session, frame, regional = make_session(tmp_path / 'recorded')
    for goal, view in zip(VALIDATION_GOALS, regional):
        save_check(session, frame, view, goal.key)
    session.validate()
    original_candidate = session.candidate['id']
    old_report = copy.deepcopy(session.candidate['report'])
    excluded = session.captures('training')[0]['id']
    path = session.path
    session.close()
    data = json.loads((path / 'session.json').read_text())
    data['version'] = 2
    (path / 'session.json').write_text(json.dumps(data))
    original = (path / 'session.json').read_bytes()
    images = {p.name: p.read_bytes() for p in (path / 'frames').iterdir()}
    result = upgrade_session(path, exclude_training=[excluded], reason='Wrong target')
    assert (Path(result['backup']) / 'session.json').read_bytes() == original
    upgraded = Session(path)
    try:
        assert upgraded.data['version'] == 3
        assert upgraded.data['candidates'][0]['report'] == old_report
        assert upgraded.candidate['id'] != original_candidate
        assert len(upgraded.captures('training')) == 8
        assert excluded not in upgraded.candidate['training_captures']
        assert upgraded.data['captures'][0]['exclusion_reason'] == 'Wrong target'
        assert upgraded.data['phase'] == 'validating'
        assert not upgraded.candidate['report']['passed']
        assert upgraded.candidate['report']['fresh_passed_regions'] == []
        assert all(r['status'] == 'confirm' for r in upgraded.candidate['report']['regions'])
        assert {p.name: p.read_bytes() for p in (path / 'frames').iterdir()} == images
    finally:
        upgraded.close()
    committed = (path / 'session.json').read_bytes()
    assert not upgrade_session(path, exclude_training=[excluded], reason='Wrong target')['changed']
    assert (path / 'session.json').read_bytes() == committed


def test_upgrade_lock_and_failure_leave_original_manifest_usable(tmp_path, monkeypatch):
    session, _, _ = make_session(tmp_path / 'recorded')
    path = session.path
    with pytest.raises(ValueError, match='writer'):
        upgrade_session(path)
    session.close()
    data = json.loads((path / 'session.json').read_text())
    data['version'] = 1
    (path / 'session.json').write_text(json.dumps(data))
    original = (path / 'session.json').read_bytes()
    from stereo_calibration import upgrade
    real_write = upgrade.atomic_bytes

    def interrupted(destination, content):
        if destination == path / 'session.json':
            raise OSError('Simulated interruption before commit')
        return real_write(destination, content)

    monkeypatch.setattr(upgrade, 'atomic_bytes', interrupted)
    with pytest.raises(OSError, match='interruption'):
        upgrade_session(path)
    assert (path / 'session.json').read_bytes() == original
    monkeypatch.setattr(upgrade, 'atomic_bytes', real_write)
    assert upgrade_session(path)['changed']
    assert not upgrade_session(path)['changed']
