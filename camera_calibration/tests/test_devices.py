"""Camera discovery must not stream, confuse metadata nodes, or lose busy inputs."""

import errno
import os
import struct

import pytest
from fastapi.testclient import TestClient

from stereo_calibration import devices
from stereo_calibration.web import create_app
from stereo_calibration.workspace import Workspace


@pytest.mark.parametrize(('capabilities', 'device_caps', 'expected'), [
    (devices.DEVICE_CAPS | 1 | 0x00800000, 0x00800000, False),  # Metadata sibling.
    (devices.DEVICE_CAPS | 1 | 0x00800000, 1, True),
    (devices.DEVICE_CAPS, 0x1000, True),  # Multi-planar capture.
    (1, 0, True),  # Older driver without device_caps.
    (2, 0, False),  # Video output only.
])
def test_query_uses_node_capabilities_and_never_streams(monkeypatch, capabilities, device_caps, expected):
    opened, closed = [], []
    monkeypatch.setattr(devices.os, 'open', lambda path, flags: opened.append((path, flags)) or 42)
    monkeypatch.setattr(devices.os, 'close', closed.append)

    def query(descriptor, operation, buffer):
        assert descriptor == 42 and operation == devices.VIDIOC_QUERYCAP
        assert len(buffer) == 104
        struct.pack_into('=II', buffer, 84, capabilities, device_caps)

    monkeypatch.setattr(devices.fcntl, 'ioctl', query)
    assert devices.capture_capable('/dev/video0') is expected
    assert opened == [('/dev/video0', os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)]
    assert closed == [42]


def test_discovery_handles_sorting_metadata_permissions_and_unplug(tmp_path, monkeypatch):
    root, dev = tmp_path / 'sys', tmp_path / 'dev'
    for index in (10, 2, 1, 0, 4):
        node = root / f'video{index}'
        node.mkdir(parents=True)
        (node / 'name').write_text('Identical camera name\n')
    (root / 'video-unrelated').mkdir()

    def inspect(path):
        if path.name == 'video2':
            raise PermissionError(errno.EACCES, 'Permission denied')
        if path.name == 'video4':
            raise FileNotFoundError(errno.ENOENT, 'Unplugged')
        return path.name != 'video1'

    monkeypatch.setattr(devices, 'capture_capable', inspect)
    result = devices.discover_cameras(root, dev)
    assert [item['index'] for item in result] == [0, 2, 10]
    assert result[1]['error'] == 'Permission denied'
    assert result[0]['path'] == str(dev / 'video0')
    assert result[0]['error'] is None
    (root / 'video10/name').unlink()
    assert [item['index'] for item in devices.discover_cameras(root, dev)] == [0, 2]


def test_query_closes_descriptor_on_failure(monkeypatch):
    closed = []
    monkeypatch.setattr(devices.os, 'open', lambda *args: 42)
    monkeypatch.setattr(devices.os, 'close', closed.append)

    def fail(*args):
        raise OSError(errno.EBUSY, 'Busy')

    monkeypatch.setattr(devices.fcntl, 'ioctl', fail)
    with pytest.raises(OSError, match='Busy'):
        devices.capture_capable('/dev/video0')
    assert closed == [42]


def test_refresh_endpoint_rescans_without_changing_workspace(tmp_path, monkeypatch):
    from stereo_calibration import web

    discovered = [{'index': 0, 'name': 'Camera', 'path': '/dev/video0', 'error': None}]
    monkeypatch.setattr(web, 'discover_cameras', lambda: list(discovered))
    with TestClient(create_app(Workspace(output=tmp_path)), base_url='http://127.0.0.1:8765') as client:
        before = client.get('/api/state').json()
        assert client.get('/api/setup').json()['devices'] == discovered
        discovered.append({'index': 2, 'name': 'Camera', 'path': '/dev/video2', 'error': None})
        response = client.get('/api/cameras')
        assert response.json()['devices'] == discovered
        assert response.headers['cache-control'] == 'no-store'
        assert client.get('/api/state').json() == before


@pytest.mark.parametrize('multiplanar', [False, True])
def test_dimensions_query_reads_full_frame_without_changing_or_streaming(monkeypatch, multiplanar):
    closed, operations = [], []
    def opened(path, flags):
        assert flags == os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC
        return 42
    monkeypatch.setattr(devices.os, 'open', opened)
    monkeypatch.setattr(devices.os, 'close', closed.append)
    def query(descriptor, operation, buffer):
        assert descriptor == 42
        assert operation == devices.VIDIOC_G_FMT
        kind = struct.unpack_from('=I', buffer)[0]
        operations.append(kind)
        if multiplanar and kind == 1:
            raise OSError(errno.EINVAL, 'Single-planar not supported')
        struct.pack_into('=II', buffer, devices._Format.fmt.offset, 3840, 1200)
    monkeypatch.setattr(devices.fcntl, 'ioctl', query)
    assert devices.current_capture_size('/dev/video0') == {'width':3840, 'height':1200}
    assert operations == ([1, 9] if multiplanar else [1])
    assert closed == [42]


@pytest.mark.parametrize('failure', ['busy', 'invalid'])
def test_dimension_failures_close_descriptor_and_do_not_invent_sizes(monkeypatch, failure):
    closed = []
    monkeypatch.setattr(devices.os, 'open', lambda *args: 42)
    monkeypatch.setattr(devices.os, 'close', closed.append)
    def query(descriptor, operation, buffer):
        if failure == 'busy':
            raise OSError(errno.EBUSY, 'Busy')
        struct.pack_into('=II', buffer, devices._Format.fmt.offset, 1281, 720)
    monkeypatch.setattr(devices.fcntl, 'ioctl', query)
    with pytest.raises(OSError if failure == 'busy' else ValueError):
        devices.current_capture_size('/dev/video0')
    assert closed == [42]


def fake_driver(monkeypatch, table, *, fail=None):
    """Serve VIDIOC_ENUM_FMT/ENUM_FRAMESIZES from {fourcc: [(kind, width, height)]}."""
    closed, operations = [], []
    monkeypatch.setattr(devices.os, 'open', lambda path, flags: 42)
    monkeypatch.setattr(devices.os, 'close', closed.append)
    formats = list(table)

    def query(descriptor, operation, buffer):
        operations.append(operation)
        assert operation in (devices.VIDIOC_ENUM_FMT, devices.VIDIOC_ENUM_FRAMESIZES)
        if fail:
            raise OSError(fail, 'driver error')
        index, field = struct.unpack_from('=II', buffer)
        if operation == devices.VIDIOC_ENUM_FMT:
            assert field == 1  # Capture formats only.
            if index >= len(formats):
                raise OSError(errno.EINVAL, 'end')
            struct.pack_into('=I', buffer, 44, int.from_bytes(formats[index].encode(), 'little'))
        else:
            sizes = table[field.to_bytes(4, 'little').decode()]
            if index >= len(sizes):
                raise OSError(errno.EINVAL, 'end')
            struct.pack_into('=III', buffer, 8, *sizes[index])

    monkeypatch.setattr(devices.fcntl, 'ioctl', query)
    return closed, operations


def test_supported_sizes_are_listed_without_streaming_or_changing_format(monkeypatch):
    stepwise = (3, 640, 480)  # Only discrete sizes are offered as choices.
    closed, operations = fake_driver(monkeypatch, {
        'MJPG': [(1, 2560, 720), (1, 640, 480), (1, 3840, 1200), stepwise],
        'YUYV': [(1, 2560, 720)],
    })
    sizes = devices.capture_sizes('/dev/video2')
    assert sizes == [{'width': 2560, 'height': 720, 'formats': ['MJPG', 'YUYV']},
                     {'width': 640, 'height': 480, 'formats': ['MJPG']},
                     {'width': 3840, 'height': 1200, 'formats': ['MJPG']}]
    assert devices.VIDIOC_G_FMT not in operations and closed == [42]
    # The largest side-by-side mode by default: a smaller one can be a narrower sensor crop.
    assert devices.stereo_size(sizes) == {'width': 3840, 'height': 1200}
    assert devices.stereo_modes(sizes) == [sizes[2], sizes[0]]
    # An explicit preference (e.g. a command-line size) is kept when offered.
    assert devices.stereo_size(sizes, (2560, 720)) == {'width': 2560, 'height': 720}
    assert devices.stereo_size(sizes, (1280, 480)) == {'width': 3840, 'height': 1200}
    single = [{'width': 1920, 'height': 1080}, {'width': 2592, 'height': 1944}]
    assert devices.stereo_size(single, (2560, 720)) is None


def test_size_listing_failures_close_the_descriptor(monkeypatch):
    closed, _ = fake_driver(monkeypatch, {'MJPG': []}, fail=errno.EBUSY)
    with pytest.raises(OSError, match='driver error'):
        devices.capture_sizes('/dev/video2')
    assert closed == [42]


@pytest.mark.parametrize(('width', 'height', 'expected'), [
    (2560, 720, True), (3840, 1200, True), (1280, 480, True), (640, 480, False),
    (1920, 1080, False), (2561, 720, False), (5120, 720, False), (0, 0, False)])
def test_side_by_side_sizes_hold_two_ordinary_eye_images(width, height, expected):
    assert devices.side_by_side(width, height) is expected


def test_discovery_recommends_the_stereo_size_not_the_leftover_one(tmp_path, monkeypatch):
    root = tmp_path / 'sys'
    for index in (0, 2, 4):
        (root / f'video{index}').mkdir(parents=True)
        (root / f'video{index}/name').write_text('Camera\n')
    offered = {
        'video0': [{'width': 1920, 'height': 1080, 'formats': ['MJPG']}],
        'video2': [{'width': 640, 'height': 480, 'formats': ['MJPG']},
                   {'width': 2560, 'height': 720, 'formats': ['MJPG']}],
    }

    def sizes(path):
        if path.name not in offered:
            raise OSError(errno.ENOTTY, 'Not supported')
        return offered[path.name]

    monkeypatch.setattr(devices, 'capture_capable', lambda path: True)
    monkeypatch.setattr(devices, 'current_capture_size', lambda path: {'width': 640, 'height': 480})
    monkeypatch.setattr(devices, 'capture_sizes', sizes)
    found = {item['index']: item for item in devices.discover_cameras(root, tmp_path / 'dev')}
    assert found[2]['format'] == {'width': 640, 'height': 480}  # Left behind by another program.
    assert found[2]['stereo'] == {'width': 2560, 'height': 720}
    assert found[2]['stereo_modes'] == [{'width': 2560, 'height': 720, 'formats': ['MJPG']}]
    assert found[0]['stereo'] is None and found[0]['sizes']  # A single-lens camera.
    assert found[0]['stereo_modes'] == []
    assert found[4]['stereo'] is None and found[4]['sizes'] is None  # Unknown: keep the current size.


def test_camera_holders_are_read_from_proc_without_touching_processes(tmp_path):
    dev, proc = tmp_path / 'dev', tmp_path / 'proc'
    dev.mkdir()
    (dev / 'video2').touch()
    (dev / 'video4').touch()
    (dev / 'by-id').mkdir()
    (dev / 'by-id/stereo').symlink_to(dev / 'video2')
    target = os.path.realpath(dev / 'video2')

    def process(pid, links, command=b'python3\0teleop.py\0--port\0'):
        (proc / str(pid) / 'fd').mkdir(parents=True)
        (proc / str(pid) / 'cmdline').write_bytes(command)
        for number, link in enumerate(links):
            (proc / str(pid) / 'fd' / str(number)).symlink_to(link)

    process(300, ['/dev/null', target])
    process(200, [target])
    process(400, [os.path.realpath(dev / 'video4')])
    process(500, [target])  # This app itself.
    (proc / '600').mkdir()  # Unreadable or exited: no fd listing.
    (proc / 'self').mkdir()
    holders = devices.camera_holders(2, proc_root=proc, dev_root=dev, exclude=500)
    assert [h['pid'] for h in holders] == [200, 300]
    assert holders[0]['command'] == 'python3 teleop.py --port'
    assert holders[0]['own'] and holders[0]['user']
    # A path or symlink to the same node finds the same holders.
    by_id = devices.camera_holders(str(dev / 'by-id/stereo'), proc_root=proc, dev_root=dev, exclude=500)
    assert [h['pid'] for h in by_id] == [200, 300]
    assert devices.camera_holders(0, proc_root=proc, dev_root=dev) == []


OFFERED = [{'width': 2560, 'height': 720, 'formats': ['MJPG', 'YUYV']},
           {'width': 3840, 'height': 1200, 'formats': ['MJPG', 'YUYV']},
           {'width': 3840, 'height': 1080, 'formats': ['MJPG']},
           {'width': 640, 'height': 480, 'formats': ['MJPG']}]


def test_a_saved_session_mode_is_checked_against_what_the_camera_offers():
    from stereo_calibration.config import CameraConfig
    largest = devices.check_mode(CameraConfig(0, 3840, 1200), OFFERED)
    assert largest is None  # The camera's largest mode: nothing to say.
    smaller = devices.check_mode(CameraConfig(0, 2560, 720), OFFERED)
    assert smaller['level'] == 'warning' and smaller['largest'] == {'width': 3840, 'height': 1200}
    assert "largest side-by-side mode is 3840 × 1200" in smaller['message']
    assert "applies only to programs that run the camera at 2560 × 720" in smaller['message']
    missing = devices.check_mode(CameraConfig(0, 2560, 960), OFFERED)
    assert missing['level'] == 'error' and "does not offer" in missing['message']
    assert "3840 × 1200, 3840 × 1080, 2560 × 720" in missing['message']
    # The size is offered, but not in the session's format.
    wrong_format = devices.check_mode(CameraConfig(0, 3840, 1080, pixel_format='YUYV'), OFFERED)
    assert wrong_format['level'] == 'error' and "3840 × 1080 YUYV" in wrong_format['message']
    assert devices.check_mode(CameraConfig(0, 2560, 720), None) is None  # Sizes unknown.


def test_a_live_session_reports_its_camera_mode_on_opening(tmp_path, monkeypatch):
    from stereo_calibration.config import BoardConfig, CameraConfig
    from stereo_calibration.controller import Controller
    from stereo_calibration.session import Session
    monkeypatch.setattr('stereo_calibration.controller.device_modes', lambda device: OFFERED)
    session = Session.create(tmp_path / 'small', BoardConfig(), CameraConfig(0, 2560, 720))
    path = session.path
    session.close()
    controller = Controller(session=Session(path))
    try:
        controller.publish()
        assert controller.state()['camera_mode']['level'] == 'warning'
    finally:
        controller.close()
    replay = Controller(session=Session(path, readonly=True), replay=True)
    try:
        replay.publish()
        assert replay.state()['camera_mode'] is None  # A replay has no camera.
    finally:
        replay.close()


def test_the_gui_starts_the_camera_at_its_largest_stereo_mode(monkeypatch):
    from stereo_calibration import cli
    seen = {}

    class Stop(Exception):
        pass

    def workspace(board, camera, **kwargs):
        seen['camera'] = camera
        raise Stop  # Before any server or camera starts.

    def run(argv):
        monkeypatch.setattr('sys.argv', ['stereo-calibrate', *argv])
        cli.main()

    monkeypatch.setattr('stereo_calibration.devices.device_modes', lambda device: OFFERED)
    monkeypatch.setattr('stereo_calibration.workspace.Workspace', workspace)
    with pytest.raises(Stop):
        run(['gui', '--no-browser'])
    assert (seen['camera'].width, seen['camera'].height) == (3840, 1200)
    with pytest.raises(Stop):
        run(['gui', '--no-browser', '--width', '2560', '--height', '720'])
    assert (seen['camera'].width, seen['camera'].height) == (2560, 720)
    monkeypatch.setattr('stereo_calibration.devices.device_modes', lambda device: None)
    with pytest.raises(Stop):
        run(['gui', '--no-browser'])
    assert (seen['camera'].width, seen['camera'].height) == (2560, 720)  # Sizes unknown.
    with pytest.raises(SystemExit):
        run(['gui', '--no-browser', '--width', '2560'])
