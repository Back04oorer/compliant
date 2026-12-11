#!/usr/bin/env python3
"""Camera helpers for the ROS 1 image tools."""
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CAMERA_NODE = ROOT / 'src/zeno-wholebody-intervation/zeno-wholebody-robot/robot_side/robot_setup/scripts/top_mjpg_camera_node.py'
CAMERA_BASES = {
    'left': '/fisheye_left/usb_cam_node/image_raw',
    'right': '/fisheye_right/usb_cam_node/image_raw',
    'top': '/top_camera/image_raw',
}


def parse_cameras(values):
    cameras = {}
    for value in values:
        role, sep, device = value.partition('=')
        if not sep or role not in CAMERA_BASES or not re.fullmatch(r'/dev/video\d+', device):
            raise ValueError('Use --camera left=/dev/video0, right=/dev/video2, or top=/dev/videoN')
        if role in cameras or device in cameras.values():
            raise ValueError('Each role and physical camera may only be selected once')
        cameras[role] = device
    if not cameras:
        raise ValueError('Select at least one camera')
    return cameras


def camera_command(role, device, width, height):
    namespace = CAMERA_BASES[role].rsplit('/', 1)[0]
    return [sys.executable, str(CAMERA_NODE), '__name:=record_camera_' + role, '__ns:=' + namespace,
            '_video_device:=' + device, '_image_width:=640', '_image_height:=480',
            '_pixel_format:=mjpeg', '_framerate:=30', '_output_width:=' + str(width),
            '_output_height:=' + str(height), '_enforce_actual_resolution:=true',
            '_enforce_actual_pixel_format:=true', '_auto_exposure:=true',
            '_camera_frame_id:=record_' + role + '_optical_frame']


def stop_cameras(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def ensure_camera_free(device, proc_root=Path('/proc')):
    from camera_access import remote_devices
    if not Path(device).is_char_device() and device not in remote_devices():
        raise ValueError('Camera device unavailable: ' + device)
    for fd in proc_root.glob('[0-9]*/fd/*'):
        try:
            if fd.resolve() == Path(device):
                raise ValueError('Camera already in use: ' + device)
        except OSError:
            continue
