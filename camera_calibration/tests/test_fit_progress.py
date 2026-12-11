"""Progress comes from completed worker work, not a timer or guessed percentage."""

import copy
import multiprocessing
import queue
import time
from concurrent.futures import Future, ProcessPoolExecutor

import pytest
from synthetic import observations
from threadpoolctl import threadpool_info, threadpool_limits

from stereo_calibration.controller import Controller
from stereo_calibration.session import configure_fit_worker, fit_snapshot


def snapshot():
    board, views, *_ = observations(5)
    return {'board':board.to_dict(), 'observations':[v.to_dict() for v in views],
            'capture_ids':[v.name for v in views], 'job':'current-fit'}


def test_progress_reports_all_stability_refits_and_restores_blas_limits():
    source = snapshot()
    unchanged = copy.deepcopy(source)
    before = {p['filepath']:p['num_threads'] for p in threadpool_info() if p['user_api'] == 'blas'}
    events = []
    def progress(event):
        assert all(p['num_threads'] == 1 for p in threadpool_info() if p['user_api'] == 'blas')
        events.append(event)
    result = fit_snapshot(source, progress=progress)
    assert source == unchanged
    assert [e['stage'] for e in events[:3]] == ['left_intrinsics', 'right_intrinsics', 'stereo_extrinsics']
    assert {e['completed_checks'] for e in events if e['stage'] == 'stability'} == set(range(6))
    assert all(e['total_checks'] == 5 for e in events)
    assert [e['percent'] for e in events] == sorted(e['percent'] for e in events)
    assert all(e['percent'] < 100 for e in events[:-1])
    assert events[-1]['stage'] == 'complete' and events[-1]['percent'] == 100
    assert len(result['diagnostics']['readiness']['views']) == 5
    after = {p['filepath']:p['num_threads'] for p in threadpool_info() if p['user_api'] == 'blas'}
    assert after == before


def test_spawned_fit_worker_delivers_progress_without_live_camera():
    context = multiprocessing.get_context('spawn')
    updates = context.Queue()
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=configure_fit_worker,
                                 initargs=(updates,)) as pool:
            future = pool.submit(fit_snapshot, snapshot())
            messages = []
            while not messages or messages[-1]['stage'] != 'complete':
                messages.append(updates.get(timeout=20))
            assert future.result(timeout=20)['diagnostics']['readiness']['passed']
        assert all(m['job'] == 'current-fit' for m in messages)
        assert messages[-1]['completed_checks'] == 5
    finally:
        updates.close()


def test_controller_ignores_delayed_progress_from_a_previous_fit():
    controller = Controller()
    try:
        controller.fit_future = Future()
        controller.fit_job = 'new'
        controller.fit_started = time.monotonic() - 2
        controller.fit_progress_queue = queue.Queue()
        for job, percent in [('old',100), ('new',37), ('old',100)]:
            controller.fit_progress_queue.put({'job':job, 'percent':percent, 'stage':'stability',
                                               'completed_checks':3, 'total_checks':9})
        controller.check_fit()
        controller.publish()
        progress = controller.state()['calculation']
        assert progress['percent'] == 37
        assert progress['completed_checks'] == 3
        assert progress['elapsed_seconds'] >= 2
    finally:
        controller.fit_progress_queue = None
        controller.close()


def test_slow_or_closed_ui_cannot_block_the_fit_on_progress(monkeypatch):
    from stereo_calibration import session
    updates = queue.Queue(maxsize=1)
    updates.put({'job':'old'})
    monkeypatch.setattr(session, '_FIT_PROGRESS_QUEUE', updates)
    result = fit_snapshot(snapshot())
    assert result['diagnostics']['readiness']['passed']
    assert updates.qsize() == 1


def test_worker_restores_nondefault_blas_limits_after_failure():
    with threadpool_limits(limits=2, user_api='blas'):
        def failed_progress(event):
            assert all(p['num_threads'] == 1 for p in threadpool_info() if p['user_api'] == 'blas')
            raise RuntimeError('Interrupted numerical work')
        with pytest.raises(RuntimeError, match='Interrupted numerical work'):
            fit_snapshot(snapshot(), progress=failed_progress)
        assert all(p['num_threads'] == 2 for p in threadpool_info() if p['user_api'] == 'blas')
