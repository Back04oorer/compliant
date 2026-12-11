"""Stream-only suspends both detector owners, never the camera or feedback."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_workspace import idle_camera  # noqa: F401

from stereo_calibration.camera import Frame
from stereo_calibration.config import BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.session import Session
from stereo_calibration.web import create_app


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.005)


def controller_fixture(tmp_path):
    session = Session.create(tmp_path/'session', BoardConfig(), CameraConfig(width=320, height=120))
    return Controller(session=session)


def test_stream_only_resume_preserves_existing_candidate_and_manifest(tmp_path, monkeypatch):
    from synthetic import observations

    from stereo_calibration.session import fit_snapshot
    board, views, *_ = observations(3)
    session = Session.create(tmp_path / 'preserve', board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for view in views:
        session.append(frame, view, role='training', frame_id=0, goals=[], signature=None, quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot()))
    session.phase('done')
    before = (session.path / 'session.json').read_bytes()
    def unexpected():
        raise AssertionError('Stream-only startup must not re-evaluate or rewrite saved results')
    monkeypatch.setattr(session, 'validate', unexpected)
    controller = Controller(session=session, stream_only=True)
    assert controller.paused and controller.stream_only
    assert (session.path / 'session.json').read_bytes() == before
    controller.close()


@pytest.mark.usefixtures("idle_camera")
def test_http_suspends_stereo_detection_but_camera_pixels_keep_advancing(tmp_path, monkeypatch):
    c = controller_fixture(tmp_path)
    calls = []
    def process(packet):
        calls.append(packet.sequence)
        c.sequence = packet.sequence
        c.inspection = {'frame_id': packet.sequence}
    monkeypatch.setattr(c, 'process', process)
    before = (c.session.path/'session.json').read_bytes()
    with TestClient(create_app(c), base_url='http://127.0.0.1:8765') as client:
        revision = client.get('/api/state').json()['workspace_id']
        def command(action):
            return client.post('/api/control', json={'action': action, 'workspace_id': revision})
        image = np.zeros((120, 320, 3), np.uint8)
        c.source.publish(Frame(1, time.monotonic(), image))
        wait_until(lambda: calls == [1])
        # Ordinary pause still permits inspection, as before this change.
        assert command('pause').status_code == 200
        c.source.publish(Frame(2, time.monotonic(), image))
        wait_until(lambda: calls == [1, 2])
        state = command('stream_only').json()
        assert state['stream_only'] and state['paused']
        assert state['frame_id'] == -1 and state['inspection'] is None
        owner = c.source
        for frame in (3, 4):
            image = np.full_like(image, frame)
            timestamp = time.monotonic()
            c.source.publish(Frame(frame, timestamp, image))
            response = client.get('/api/live.png', params={'workspace_id': revision})
            assert int(response.headers['X-Frame-Id']) == frame
            assert float(response.headers['X-Frame-Timestamp-Monotonic']) == timestamp
            np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(response.content, np.uint8), 1), image)
        time.sleep(.08)
        assert calls == [1, 2] and c.source is owner and owner.thread.is_alive()
        assert command('resume_detection').json()['paused']
        wait_until(lambda: calls[-1] == 4)
        assert command('stream_only').status_code == 200
        state = command('resume').json()
        assert not state['stream_only'] and not state['paused']
        assert client.post('/api/control', json={'action': 'stream_only', 'workspace_id': 'old'}).status_code == 409
    assert (c.session.path/'session.json').read_bytes() == before

