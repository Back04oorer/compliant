"""Discover Linux camera inputs without starting streams or changing camera settings."""

import ctypes
import errno
import fcntl
import os
import pwd
import struct
from pathlib import Path

# linux/videodev2.h: _IOR('V', 0, struct v4l2_capability), 104-byte structure.
VIDIOC_QUERYCAP = 0x80685600
VIDEO_CAPTURE = 0x00000001 | 0x00001000  # Single- or multi-planar image capture.
DEVICE_CAPS = 0x80000000


# v4l2_format's 200-byte union includes pointers, hence its native ABI alignment.
class _FormatUnion(ctypes.Union):
    _fields_ = [('raw', ctypes.c_ubyte * 200), ('alignment', ctypes.c_void_p)]


class _Format(ctypes.Structure):
    _fields_ = [('type', ctypes.c_uint32), ('fmt', _FormatUnion)]


VIDIOC_G_FMT = (3 << 30) | (ctypes.sizeof(_Format) << 16) | (ord('V') << 8) | 4
# _IOWR('V', 2, struct v4l2_fmtdesc) and _IOWR('V', 74, struct v4l2_frmsizeenum).
VIDIOC_ENUM_FMT = (3 << 30) | (64 << 16) | (ord('V') << 8) | 2
VIDIOC_ENUM_FRAMESIZES = (3 << 30) | (44 << 16) | (ord('V') << 8) | 74
FRMSIZE_DISCRETE = 1
# Each eye of a side-by-side frame is between square and 2:1 wide.
SIDE_BY_SIDE_ASPECT = (2.0, 4.0)


def current_capture_size(path):
    """Read the driver's current full-frame dimensions without starting/changing I/O."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        for capture_type in (1, 9):  # VIDEO_CAPTURE, VIDEO_CAPTURE_MPLANE.
            buffer = bytearray(ctypes.sizeof(_Format))
            struct.pack_into('=I', buffer, 0, capture_type)
            try:
                fcntl.ioctl(descriptor, VIDIOC_G_FMT, buffer)
            except OSError as error:
                if error.errno == errno.EINVAL and capture_type == 1:
                    continue
                raise
            width, height = struct.unpack_from('=II', buffer, _Format.fmt.offset)
            if width < 2 or width % 2 or height < 1:
                raise ValueError('Reported dimensions are not valid for side-by-side stereo.')
            return {'width': width, 'height': height}
    finally:
        os.close(descriptor)


def _enumerate(descriptor, operation, size, fields):
    """Yield driver table entries until the index runs past the end (EINVAL)."""
    for index in range(256):
        buffer = bytearray(size)
        struct.pack_into('=II', buffer, 0, index, *fields)
        try:
            fcntl.ioctl(descriptor, operation, buffer)
        except OSError as error:
            if error.errno == errno.EINVAL:
                return
            raise
        yield buffer


def capture_sizes(path):
    """List the discrete full-frame sizes the driver offers, without starting/changing I/O."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        sizes = {}
        for description in _enumerate(descriptor, VIDIOC_ENUM_FMT, 64, (1,)):
            fourcc = struct.unpack_from('=I', description, 44)[0]
            name = fourcc.to_bytes(4, 'little').decode('ascii', 'replace')
            for entry in _enumerate(descriptor, VIDIOC_ENUM_FRAMESIZES, 44, (fourcc,)):
                kind, width, height = struct.unpack_from('=III', entry, 8)
                if kind == FRMSIZE_DISCRETE:
                    sizes.setdefault((width, height), []).append(name)
        return [{'width': w, 'height': h, 'formats': f} for (w, h), f in sizes.items()]
    finally:
        os.close(descriptor)


def side_by_side(width, height):
    """Whether a full frame can hold two side-by-side eye images."""
    low, high = SIDE_BY_SIDE_ASPECT
    return width >= 2 and width % 2 == 0 and height > 0 and low <= width / height <= high


def stereo_modes(sizes):
    """The side-by-side sizes a camera offers, largest (most sensor pixels) first."""
    stereo = [s for s in sizes if side_by_side(s['width'], s['height'])]
    return sorted(stereo, key=lambda s: (s['width'] * s['height'], s['width']), reverse=True)


def stereo_size(sizes, preferred=None):
    """The preferred side-by-side size if offered, otherwise the largest one, else None.

    The largest is the default: a smaller mode of the same camera can be a crop of the
    sensor with a narrower view, and a calibration applies only to the mode it was
    captured in, so the choice must be deliberate rather than an app default."""
    stereo = [(s['width'], s['height']) for s in stereo_modes(sizes)]
    if not stereo:
        return None
    width, height = preferred if preferred in stereo else stereo[0]
    return {'width': width, 'height': height}


def mode_text(width, height, pixel_format=None):
    return f"{width} × {height}" + (f" {pixel_format}" if pixel_format else "")


def check_mode(camera, sizes):
    """Compare a session's saved camera mode with what the camera offers (``sizes`` from
    ``capture_sizes``; None when unknown). Returns None when nothing needs saying,
    otherwise {'level': 'error'|'warning', 'message', 'offered', 'largest'}.

    A mode the camera does not offer cannot stream. A smaller mode than the camera's
    largest is valid, but its calibration applies only to programs running that mode."""
    if not sizes:
        return None
    modes = stereo_modes(sizes)
    largest = {'width': modes[0]['width'], 'height': modes[0]['height']} if modes else None
    offered = ", ".join(mode_text(m['width'], m['height']) for m in modes) or "no side-by-side size"
    saved = mode_text(camera.width, camera.height, camera.pixel_format)
    entry = next((s for s in sizes if (s['width'], s['height']) == (camera.width, camera.height)),
                 None)
    if entry is None or (camera.pixel_format and entry.get('formats')
                         and camera.pixel_format not in entry['formats']):
        return {'level': 'error', 'offered': modes, 'largest': largest,
                'message': (f"This session was captured at {saved}, which this camera does not "
                            f"offer (side-by-side: {offered}). Connect the camera it was made "
                            "with, or start a new session.")}
    if largest and (camera.width, camera.height) != (largest['width'], largest['height']):
        return {'level': 'warning', 'offered': modes, 'largest': largest,
                'message': (f"This session uses {saved}; the camera's largest side-by-side mode "
                            f"is {mode_text(largest['width'], largest['height'])}. Its "
                            "calibration applies only to programs that run the camera at "
                            f"{mode_text(camera.width, camera.height)}.")}
    return None


def device_modes(device, dev_root=Path('/dev')):
    """The sizes a camera index or path offers, read-only; None when they cannot be read."""
    try:
        return capture_sizes(device_path(device, dev_root)) or None
    except OSError:
        return None


def capture_capable(path):
    """Use this node's capabilities, not the union for the whole USB device."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        capability = bytearray(104)
        fcntl.ioctl(descriptor, VIDIOC_QUERYCAP, capability)
        capabilities, device_caps = struct.unpack_from('=II', capability, 84)
        effective = device_caps if capabilities & DEVICE_CAPS else capabilities
        return bool(effective & VIDEO_CAPTURE)
    finally:
        os.close(descriptor)


def discover_cameras(sys_root=Path('/sys/class/video4linux'), dev_root=Path('/dev'),
                     preferred=None):
    """Keep inaccessible nodes visible; exclude only confirmed non-image inputs.

    ``format`` is whatever size the last program left the driver at; ``stereo`` is the
    side-by-side size to use: ``preferred`` when given and offered, otherwise the largest.
    It is None when the camera offers no side-by-side size, or when its sizes are unknown
    (``sizes`` None). ``stereo_modes`` lists every side-by-side size, largest first.
    """
    devices = []
    nodes = [path for path in sys_root.glob('video*') if path.name[5:].isdigit()]
    for node in sorted(nodes, key=lambda path: int(path.name[5:])):
        path = dev_root / node.name
        try:
            name = (node / 'name').read_text().strip() or node.name
        except FileNotFoundError:
            continue  # Unplugged during enumeration.
        except OSError:
            name = node.name
        error = None
        try:
            if not capture_capable(path):
                continue
        except FileNotFoundError:
            continue
        except OSError as failure:
            # Permissions/busy drivers should not make a camera silently disappear.
            error = failure.strerror or str(failure)
        dimensions, format_error, sizes = None, error, None
        if error is None:
            try:
                dimensions = current_capture_size(path)
            except (OSError, ValueError) as failure:
                format_error = str(failure)
            try:
                sizes = capture_sizes(path) or None
            except OSError:
                sizes = None  # Older drivers may not list sizes; fall back to the current one.
        devices.append({'index': int(node.name[5:]), 'name': name, 'path': str(path),
                        'error': error, 'format': dimensions, 'format_error': format_error,
                        'sizes': sizes, 'stereo': stereo_size(sizes or [], preferred),
                        'stereo_modes': stereo_modes(sizes or [])})
    return devices


def device_path(device, dev_root=Path('/dev')):
    """The device node a camera index or path refers to, with symlinks resolved."""
    path = dev_root / f'video{device}' if str(device).isdigit() else Path(device)
    return os.path.realpath(path)


def camera_holders(device, *, proc_root=Path('/proc'), dev_root=Path('/dev'), exclude=None):
    """Processes that have the camera node open, read from /proc without touching them.

    Processes whose open files this account cannot read are not listed.
    """
    target = device_path(device, dev_root)
    holders = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == exclude:
            continue
        try:
            links = [os.readlink(fd) for fd in (entry / 'fd').iterdir()]
            if target not in links:
                continue
            uid = entry.stat().st_uid
            command = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue  # Exited, or another account's process.
        try:
            user = pwd.getpwuid(uid).pw_name
        except KeyError:
            user = str(uid)
        holders.append({'pid': int(entry.name), 'user': user, 'own': uid == os.getuid(),
                        'command': command.strip()[:300]})
    return sorted(holders, key=lambda holder: holder['pid'])
