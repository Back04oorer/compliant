"""Adaptive decisions use real numeric evidence; workflow retries have no cap."""

import copy
import json
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
from synthetic import corner_views, observations, regional_observations

from stereo_calibration.calibration import fit
from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.guidance import CORNER_TARGETS, CORNER_VIEWS, VALIDATION_GOALS
from stereo_calibration.observations import Observation
from stereo_calibration.readiness import assess_readiness
from stereo_calibration.session import Session, fit_snapshot


@pytest.mark.parametrize('lens_model', ['fisheye', 'pinhole', 'rational'])
def test_known_geometry_is_stable_with_partial_unequal_views(lens_model):
    board, views, *_ = observations(16 if lens_model == 'rational' else 9, lens_model=lens_model)
    for i, view in enumerate(views):
        view.left_ids, view.left_points = view.left_ids[i % 4:], view.left_points[i % 4:]
        view.right_ids, view.right_points = view.right_ids[3:], view.right_points[3:]
    model, _ = fit(views, board, lens_model=lens_model)
    report = assess_readiness(views, board, model)
    assert report['passed'], report
    assert report['worst_shift_px'] < .1
    assert not report['suggested_goals']
    assert len(report['views']) == len(views)


def test_sparse_rational_fit_cannot_hide_a_failed_inverse_mapping():
    board, views, *_ = observations(9, lens_model='rational')
    for i, view in enumerate(views):
        view.left_ids, view.left_points = view.left_ids[i % 4:], view.left_points[i % 4:]
        view.right_ids, view.right_points = view.right_ids[3:], view.right_points[3:]
    model, _ = fit(views, board, lens_model='rational')
    assert max(model.rms) < .01
    report = assess_readiness(views, board, model)
    assert not report['passed']
    assert any('Undistortion' in row.get('error', '') for row in report['views'])
    assert report['suggested_goals']


def test_real_cardboard_fit_requests_support_for_influential_bottom_tilt():
    data = json.loads((Path(__file__).parent / 'data/cardboard_training.json').read_text())
    board = BoardConfig(**data['board'])
    views = [Observation.from_dict(view) for view in data['observations']]
    model, diagnostics = fit(views, board)
    # Per-eye seeds are unchanged; joint stereo refinement then trades a little mono RMS
    # for mutual consistency. Low residual alone must not mean ready.
    assert max(diagnostics['joint_refinement']['initial_rms_px']) < .31
    assert max(model.rms) < .32
    report = assess_readiness(views, board, model)
    assert not report['passed']
    # Joint refinement is less sensitive to one omitted view (5.5 px before it).
    assert 1.5 < report['worst_shift_px'] < 2
    assert report['influential_capture'] == 'd498030ebae7'
    assert report['weakest_component'] == 'right_mapping_p95_px'
    assert {'tilt-bottom', 'upper-right'} <= set(report['suggested_goals'])
    assert 'Right camera intrinsics' in report['reason']
    assert 'edge tilt' in report['reason']
    assert 'e7a3dc263ef5' not in {v['omitted_capture'] for v in report['views']}


def test_failed_resampling_is_not_a_pass(monkeypatch):
    board, views, *_ = observations(5)
    model, _ = fit(views, board)
    def failed(*args, **kwargs):
        raise ValueError('Insufficient independent orientations')
    monkeypatch.setattr('stereo_calibration.readiness.fit', failed)
    report = assess_readiness(views, board, model)
    assert not report['passed']
    assert report['score'] == 0
    assert report['worst_shift_px'] is None
    assert report['suggested_goals']
    assert all('error' in row for row in report['views'])
    assert not assess_readiness(views[:3], board, model)['passed']


def test_repeated_failures_trigger_bounded_rounds_then_stop_without_looping(tmp_path):
    from stereo_calibration.readiness import MAX_REGION_ROUNDS

    board, training, K, D, R, T = observations(9)
    session = Session.create(tmp_path / 'adaptive', board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for view in training:
        session.append(frame, view, role='training', frame_id=0, goals=[], signature=None, quality=[])
    result = fit_snapshot(session.training_snapshot())
    session.accept_fit(result)
    controller = Controller(session=session)
    checks = regional_observations(board, K, D, R, T)
    bad = copy.deepcopy(checks[1])
    bad.right_points[:, 1] += 6

    def fail_twice(cycle):
        for attempt in range(2):
            session.append(frame, copy.deepcopy(bad), role='validation', frame_id=cycle * 2 + attempt,
                           goals=['check-upper-left'], signature=None, quality=[], region='check-upper-left')
            controller.after_capture()
            controller.publish()
            assert controller.state()['progress']['percent'] < 100
            if attempt == 0:  # One automatic recapture rules out a bad capture.
                assert controller.phase == 'validating'
                assert controller.state()['retry']
                assert controller.next_goal.key == 'check-upper-left'

    try:
        for cycle in range(MAX_REGION_ROUNDS):
            fail_twice(cycle)
            assert controller.phase == 'collecting' and not controller.paused
            request = session.data['training_request']
            assert request['trigger'] == {'kind': 'region', 'region': 'check-upper-left'}
            assert f'round {cycle + 1} of {MAX_REGION_ROUNDS}' in request['reason']
            # A corner region needs new far-corner views beyond those already counted.
            assert 'corner-upper-left' in request['goals']
            assert request['corner_targets']['upper-left'] > controller.corner_counts['upper-left']
            assert len(session.training_snapshot()['observations']) == len(training)
            # Supply the next completed fit directly: this test exercises the decision
            # lifecycle, not another identical numeric fit.
            session.accept_fit(copy.deepcopy(result))
            controller.recheck_candidate()
            assert controller.phase == 'validating'
        rounds = sum(e['event'] == 'additional_training' for e in session.data['events'])
        fail_twice(MAX_REGION_ROUNDS)
        # The limit is reached: stop with a report rather than another round or retry loop.
        assert controller.phase == 'needs_attention' and controller.paused
        assert 'training_request' not in session.data
        assert sum(e['event'] == 'additional_training' for e in session.data['events']) == rounds
        controller.publish()
        state = controller.state()
        assert f'after {MAX_REGION_ROUNDS} targeted training rounds' in state['stop_reason']
        assert not state['report']['passed']
        with pytest.raises(ValueError, match='targeted training rounds'):
            controller._command('resume', {})
        assert controller.phase == 'needs_attention'
        path = session.path
    finally:
        controller.close()
    reopened = Controller(session=Session(path))
    try:  # The decision is reproduced from recorded rounds, not reset by a restart.
        assert reopened.phase == 'needs_attention'
        assert 'targeted training rounds' in reopened.stop_reason
    finally:
        reopened.close()


def test_capture_problems_never_trigger_training():
    from stereo_calibration.readiness import next_action

    order = [g.key for g in VALIDATION_GOALS]
    base = {'candidate': 'c', 'fit_passed': True, 'readiness': {'passed': True}}
    placement = {'name': 'v2', 'active': True, 'passed': False, 'attempt': 2, 'region': 'check-top',
                 'capture_candidate': 'c', 'issues': [{'kind': 'position'}]}
    assert next_action({**base, 'validation_views': [placement]}, [], order)['kind'] == 'continue'
    calibration = {**placement, 'issues': [{'kind': 'rectification'}], 'failed_checks': ['x']}
    action = next_action({**base, 'validation_views': [calibration]}, [], order)
    assert action['kind'] == 'train' and action['trigger'] == {'kind': 'region', 'region': 'check-top'}
    first = {**calibration, 'attempt': 1}
    assert next_action({**base, 'validation_views': [first]}, [], order)['kind'] == 'continue'
    stale = {**calibration, 'capture_candidate': 'older'}
    assert next_action({**base, 'validation_views': [stale]}, [], order)['kind'] == 'continue'
    unstable = {**base, 'readiness': {'passed': False, 'reason': 'Far lower left corner moves.'},
                'validation_views': []}
    assert next_action(unstable, [], order)['kind'] == 'train'
    events = [{'event': 'additional_training', 'trigger': {'kind': 'stability'}}] * 3
    assert next_action(unstable, events, order)['kind'] == 'stop'


def test_numerical_fit_failure_retries_automatically_without_attempt_limit(tmp_path):
    board, training, *_ = observations(5)
    session = Session.create(tmp_path / 'fit-failure', board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for view in training:
        session.append(frame, view, role='training', frame_id=0, goals=[], signature=None, quality=[])
    controller = Controller(session=session)
    try:
        for _ in range(6):
            future = Future()
            future.set_exception(ValueError('Too few usable poses remain after training corner filtering.'))
            controller.fit_future, controller.final_fit = future, True
            controller.check_fit()
            assert controller.phase == 'collecting'
            assert not controller.paused
            assert controller.error is None
            assert controller.next_goal.key == 'tilt-left'
            assert 'Too few usable poses' in session.data['training_request']['reason']
    finally:
        controller.close()


def test_completed_worker_fit_automatically_requests_new_support_and_survives_resume(
        tmp_path, monkeypatch):
    import time

    # Hand-held coverage only; the work-surface steps are covered in test_work_surface.
    monkeypatch.setattr("stereo_calibration.controller.SURFACE_REQUIRED",
                        {"surface": 0, "surface-tilt": 0})
    board, training, K, D, R, T = observations(12)
    training += regional_observations(board, K, D, R, T)
    # Complete far-corner coverage, so the injected fit is a final training fit.
    for name in CORNER_TARGETS:
        training += corner_views(board, K, D, R, T, name, CORNER_VIEWS)
    session = Session.create(tmp_path / 'support', board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for view in training:
        session.append(frame, view, role='training', frame_id=0, goals=[], signature=None, quality=[])
    result = fit_snapshot(session.training_snapshot(), assess_stability=False)
    # Numerical sensitivity is tested separately above; inject its outcome here
    # to exercise the process-worker completion and automatic workflow transition.
    result['diagnostics']['readiness'] = {
        'passed':False, 'score':.1, 'worst_shift_px':5.,
        'suggested_goals':['tilt-bottom', 'top'],
        'reason':'Right camera intrinsics need more bottom-tilt support.',
    }
    controller = Controller(session=session)
    future = Future()
    future.set_result(result)
    controller.fit_future, controller.final_fit = future, True
    controller.fit_started = time.monotonic()
    controller.check_fit()
    controller.publish()
    assert controller.phase == 'collecting'
    assert session.candidate is None
    assert len(session.data['candidates']) == 1
    assert controller.next_goal.key == 'tilt-bottom'
    assert {'tilt-bottom', 'top'}.isdisjoint(controller.done_goals)
    assert not controller.paused
    assert controller.state()['refinement_reason'].startswith('Right camera intrinsics')
    assert controller.state()['progress']['training_remaining'] == 2
    path = session.path
    controller.close()
    resumed = Controller(session=Session(path))
    assert resumed.paused
    assert resumed.next_goal.key == 'tilt-bottom'
    assert resumed.state()['progress']['percent'] < 100
    resumed.close()
    replay = Controller(session=Session(path, readonly=True), replay=True)
    assert not replay.state()['report']['readiness']['passed']
    replay.close()
