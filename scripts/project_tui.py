#!/usr/bin/env python3
"""Terminal menu for NERO and offline dataset tools."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from tui_inputs import Cancelled, choice, interactive, image_size, number, path as select_path, text as ask

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = {
    "1": ("Preview NERO and gripper", "preview"),
    "2": ("Plan with MoveIt", "plan"),
    "3": ("Start NERO driver and MoveIt", "robot"),
    "p": ("Preview cameras", "preview-cameras"),
    "k": ("Calibrate Top stereo fisheye", "calibrate-top"),
    "c": ("Convert recorded bag to RGB dataset", "convert-rgb"),
    "s": ("RGB ACT smoke test", "act-smoke"),
    "t": ("Train RGB ACT", "act-train"),
    "m": ("Check recorded PiPER ACT model", "act-test"),
    "b": ("Check recorded PiPER trajectory", "bag-replay"),
}


def checkpoint_directory(path):
    if not (path / 'config.json').is_file() or not (path / 'model.safetensors').is_file():
        raise ValueError('Choose a complete pretrained_model with config.json and model.safetensors')


def recording_directory(path):
    if not list(path.glob('episode_*/episode.bag')):
        raise ValueError('Session must contain episode_*/episode.bag files')
    if list(path.glob('episode_*/*.bag.active')):
        raise ValueError('Recording is still active; finish saving before conversion')
    if list(path.glob('episode_*/BAD_ROSBAG.txt')):
        raise ValueError('Session contains BAD_ROSBAG episodes; choose a reviewed session')
    manifest = path / 'recording_cameras.json'
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        if not isinstance(data['image_topics'], dict) or not data['image_topics']:
            raise ValueError('Recording camera topics are missing')
        if any(type(data[key]) is not int or data[key] <= 0 for key in ('width', 'height')):
            raise ValueError('Recording image dimensions must be positive integers')


def dataset_arm_mode(path):
    features = json.loads((path / 'meta/info.json').read_text())['features']
    dims = (features['observation.state']['shape'], features['action']['shape'])
    if dims == ([14], [7]):
        return 'single'
    if dims == ([28], [14]):
        return 'bimanual'
    raise ValueError('Expected state14/action7 or state28/action14; convert the dataset first')


def json_file(path):
    json.loads(path.read_text())


def absolute_topic(value):
    if not value.startswith('/'):
        raise ValueError('Topic must be an absolute ROS topic')
    return value


def replay_duration(value):
    if value.lower() == 'all':
        return 'all'
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError('Use all or a finite duration greater than zero')
    return str(result)


def camera_devices():
    from camera_access import remote_devices
    devices = []
    for entry in sorted(Path('/sys/class/video4linux').glob('video*')):
        device = Path('/dev') / entry.name
        try:
            if device.is_char_device() and (entry / 'index').read_text().strip() == '0':
                devices.append(str(device))
        except OSError:
            continue
    devices = list(dict.fromkeys(devices + remote_devices()))
    if not devices:
        raise ValueError('No camera devices mapped into this environment')
    return devices


def camera_window_command(devices, preview_only=False, top_only=False):
    command = ['bash', str(ROOT / 'scripts/camera_window.sh')]
    for device in devices:
        command += ['--device', device]
    if preview_only:
        command.append('--preview-only')
    if top_only:
        command.append('--top-only')
    return command


def select_camera_roles(top_only=False):
    devices = camera_devices()
    print('Opening live camera selection window. ' +
          ('Click Top under the calibration camera, then Confirm.' if top_only else
           'Choose each view by its image, then Confirm.'), flush=True)
    command = camera_window_command(devices, top_only=top_only)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while True:
        try:
            stdout, stderr = process.communicate()
            break
        except KeyboardInterrupt:
            # The selector must release its camera processes before we return.
            continue
    if process.returncode == 2:
        raise Cancelled(stderr.strip() or 'Camera selection cancelled')
    if process.returncode:
        raise ValueError(stderr.strip() or 'Camera selection cancelled')
    chosen = json.loads(stdout)
    if (not isinstance(chosen, dict) or not chosen or not set(chosen) <= {'left', 'right', 'top'}
            or (top_only and set(chosen) != {'top'})
            or any(device not in devices for device in chosen.values())
            or len(set(chosen.values())) != len(chosen)):
        raise ValueError('Invalid camera selection returned by preview window')
    return chosen


def data_command(action, training_python):
    if action == 'bag-replay':
        bags = sorted((ROOT / 'rosbag_data').glob('*/episode_*/*.bag'), key=lambda p: p.stat().st_mtime, reverse=True)
        bag = select_path('Finalized rosbag file', ROOT / 'rosbag_data', suffix='.bag',
                          default=bags[0] if bags else '', candidates=bags)
        source = choice('Bag values: mux=recorded commands, state=measured positions', ('mux', 'state'), 'mux')
        mode = 'check'
        start = number('Start in recording (seconds)', '0', minimum=0)
        duration = ask('Recorded duration (all=whole episode, or seconds)', 'all', replay_duration)
        duration_args = [] if duration == 'all' else ['--duration', duration]
        speed = number('Replay speed', '1', minimum=0, maximum=1, exclusive_minimum=True)
        output = ROOT / 'outputs/rosbag_replays' / time.strftime('%Y%m%d_%H%M%S')
        return ['/opt/piper-inference/bin/python', str(ROOT / 'scripts/replay_rosbag.py'),
                '--bag', str(bag), '--source', source, '--mode', mode, '--start', str(start),
                *duration_args, '--speed', str(speed), '--output-dir', str(output), '--rules', 'recording']
    if action == 'act-test':
        candidates = [path for path in (ROOT / 'outputs').glob('*/checkpoints/*/pretrained_model')
                      if (path / 'config.json').is_file() and (path / 'model.safetensors').is_file()]
        latest = max(candidates, key=lambda path: (path / 'config.json').stat().st_mtime).resolve() if candidates else ''
        checkpoint = select_path('Trained checkpoint', ROOT / 'outputs', kind='directory',
                                 default=latest, candidates=sorted(candidates), validate=checkpoint_directory)
        observation = select_path('Recorded observation NPZ', ROOT, suffix='.npz')
        device = choice('Inference device', ('cuda', 'cpu'), 'cuda')
        output = ROOT / 'outputs/model_tests' / ('predictions_' + time.strftime('%Y%m%d_%H%M%S'))
        return ['/opt/piper-inference/bin/python', str(ROOT / 'scripts/predict_rgb_act.py'), '--checkpoint', str(checkpoint),
                '--observation-npz', str(observation), '--device', device, '--output-dir', str(output)]
    if action == "convert-rgb":
        sessions = sorted({p.parent.parent for p in (ROOT / 'rosbag_data').glob('*/episode_*/episode.bag')})
        session = select_path('Rosbag session directory', ROOT / 'rosbag_data', kind='directory',
                              candidates=sessions, validate=recording_directory)
        output = select_path('New RGB dataset directory', ROOT / 'data/lerobot', kind='directory', new=True,
                             default=ROOT / 'data/lerobot' / (session.name + '_rgb'))
        manifest_path = session / 'recording_cameras.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        topics = manifest['image_topics'] if manifest else None
        indices = ','.join(str(index) for role, index in [('top', 1), ('left', 2), ('right', 3)]
                           if role in topics) if topics else 'all'
        task = ask("Task description")
        top_format = 'mono' if manifest else choice("Top image format", ("mono", "sbs"), "sbs")
        topic = topics.get('top', '/top_camera/image_raw/compressed') if topics else ask(
            "Top compressed image topic", "/top_stereo/color/image_raw/compressed" if top_format == "sbs" else "", absolute_topic)
        width, height = image_size('RGB output size (WIDTHxHEIGHT)',
                                   f"{manifest['width']}x{manifest['height']}" if manifest else '640x320')
        command = [str(training_python), str(ROOT / "training/scripts/convert_rosbag_to_lerobot.py"),
                   "--session-dir", str(session), "--output-root", str(output.parent),
                   "--dataset-id", output.name, "--task", task, "--fps", "30",
                   "--action-source", "mux", "--convert-to-v30", "--obs-indices", indices,
                   "--state-indices", "1-14,22-35", "--action-indices", "all",
                   "--top-camera-topic", topic,
                   "--left-wrist-topic", topics.get('left', '/fisheye_left/usb_cam_node/image_raw/compressed') if topics else '/fisheye_left/usb_cam_node/image_raw/compressed',
                   "--right-wrist-topic", topics.get('right', '/fisheye_right/usb_cam_node/image_raw/compressed') if topics else '/fisheye_right/usb_cam_node/image_raw/compressed',
                   "--image-width", str(width), "--image-height", str(height)]
        if top_format == "sbs":
            command.append("--lfv-top-crop")
            for label, flag in [("Camera calibration JSON", "--actfs-calibration-json"),
                                ("Camera processing metadata JSON", "--actfs-processing-metadata")]:
                path = select_path(label, ROOT / "data/calibration", suffix=".json", validate=json_file)
                command += [flag, str(path)]
        return command
    datasets = sorted(p.parent.parent for p in (ROOT / 'data/lerobot').glob('*/meta/info.json'))
    dataset = select_path('LeRobot dataset directory', ROOT / 'data/lerobot', kind='directory',
                          candidates=datasets, validate=dataset_arm_mode)
    arm_mode = dataset_arm_mode(dataset)
    smoke = action == 'act-smoke'
    suffix = '_rgb_act_smoke' if smoke else '_rgb_act'
    output = select_path('New training output directory', ROOT / 'outputs', kind='directory', new=True,
                         default=ROOT / 'outputs' / (dataset.name + suffix))
    command = [str(training_python), str(ROOT / "scripts/train_act.py"),
               "--dataset", str(dataset), "--output", str(output), "--arm-mode", arm_mode]
    if smoke:
        command.append("--smoke")
    else:
        steps = number("Training steps", "80000", minimum=1, integer=True)
        batch = number("Batch size", "16", minimum=1, integer=True)
        command += ["--steps", str(steps), "--batch-size", str(batch)]
    return command


def run_data_action(action, training_python, execute):
    inference = action in {'act-test', 'bag-replay'}
    if inference and not Path('/.dockerenv').exists():
        raise ValueError('Model testing runs inside piper-control. Enter with: '
                         'docker exec -it -w /opt/piper piper-control bash, then run '
                         'python3 scripts/project_tui.py --execute')
    command = data_command(action, training_python)
    print(shlex.join(command), flush=True)
    if not execute:
        print("PREVIEW ONLY. Restart the TUI with --execute to run this action.")
        return
    # Keep ROS Python packages out of the independent training interpreter.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    runtime_python = command[0] if inference else str(training_python)
    modules = ["numpy", "pandas", "cv2", "pyarrow", "lerobot", "rosbags", "torch"] if action == "convert-rgb" else ["torch", "lerobot", "torchcodec"]
    if action == 'bag-replay':
        modules = ['numpy']
    elif inference:
        modules = ["torch", "lerobot", "cv2"]
    probe = """import importlib.util
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    sys.exit('Use a separate Python 3.10-3.12 training environment')
missing = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]
if missing:
    sys.exit('Missing training dependencies: ' + ', '.join(missing))
"""
    try:
        subprocess.run([runtime_python, "-c", probe, *modules], env=env,
                       check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        if inference:
            raise ValueError("Container inference environment is missing. See docs/09_docker_inference.md. " + str(error)) from error
        raise ValueError("Training Python unavailable or missing dependencies. Set --training-python to an installed "
                         "training environment; see docs/00_installation.md. " + str(error)) from error
    print("This action owns this terminal; Ctrl-C stops it.", flush=True)
    if action == 'act-test':
        process = subprocess.Popen(command, env=env, cwd=ROOT)
        while True:
            try:
                result = process.wait()
                break
            except KeyboardInterrupt:
                # The launcher/bridge handle Ctrl-C and must finish the slow return before cleanup.
                continue
    else:
        result = subprocess.call(command, env=env, cwd=ROOT)
    if result:
        print(f"Action exited with status {result}; review the output above.")


def run_calibration_action(calibration_python, execute):
    print("Top must output both fisheye views in ONE side-by-side frame.")
    device = select_camera_roles(top_only=True)['top']
    print(f"Selected Top camera: {device}", flush=True)
    width, height = image_size('Native FULL side-by-side size (WIDTHxHEIGHT)', '2560x720', even_width=True)
    fps = number('Requested camera FPS', '30', minimum=1, integer=True)
    board = choice('Board preset', ('stereo-charuco-7x5-38-a4-v1', 'existing-20mm', 'a4-30mm'),
                   'stereo-charuco-7x5-38-a4-v1')
    output = select_path('Calibration sessions directory', ROOT / 'data/calibration', kind='directory',
                         default=ROOT / 'data/calibration/top_stereo', allow_new=True)
    port = number('Local dashboard port', '8765', minimum=1, maximum=65535, integer=True)
    command = [str(calibration_python), str(ROOT / "scripts/calibrate_top_camera.py"),
               "gui", "--camera", device, "--width", str(width), "--height", str(height),
               "--fps", str(fps), "--board", board, "--output", str(output), "--port", str(port)]
    if Path("/.dockerenv").exists():
        command.append("--no-browser")
    print(shlex.join(command), flush=True)
    if not execute:
        print("PREVIEW ONLY. Add --execute to start the calibration dashboard.")
        return
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        subprocess.run([str(calibration_python), str(ROOT / "scripts/calibrate_top_camera.py"), "--check"],
                       env=env, check=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Run bash scripts/setup_calibration.sh in this environment first, or set "
                         "--calibration-python to its Python executable. " + str(error)) from error
    print(f"Open http://127.0.0.1:{port} in your browser. Verify the printed board dimensions in Setup.")
    print("This terminal owns the dashboard. Ctrl-C stops it and releases its camera.", flush=True)
    process = subprocess.Popen(command, env=env, cwd=ROOT)
    while True:
        try:
            result = process.wait()
            break
        except KeyboardInterrupt:
            continue
    if result:
        print(f"Calibration exited with status {result}; review the output above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/hardware.local.json")
    parser.add_argument("--execute", action="store_true", help="run the selected command instead of previewing it")
    parser.add_argument("--training-python", type=Path, default=ROOT / ".venv-training/bin/python",
                        help="Independent Python 3.10-3.12 environment for RGB conversion and ACT")
    parser.add_argument("--calibration-python", type=Path,
                        default=ROOT / "external/fisheye_calibration/camera_calib_charuco/.venv/bin/python",
                        help="Independent Python 3.12 environment for the Top fisheye dashboard")
    args = parser.parse_args()
    mode = "EXECUTE" if args.execute else "PREVIEW"

    while True:
        try:
            print(f"\nNERO ({mode})")
            options = [f"{key}. {label}" for key, (label, _) in ACTIONS.items()] + ["q. Quit"]
            if interactive():
                key = choice("Action", options, options[0]).split(".", 1)[0]
            else:
                print("\n".join(options))
                key = input("> ").strip().lower()
            if key in ("q", "quit"):
                return 0
            if key not in ACTIONS:
                continue
            label, action = ACTIONS[key]
            print(f"[{mode}] {label}", flush=True)
            if action in ("preview", "plan", "robot"):
                command = [sys.executable, str(ROOT / "scripts/nero.py"), action, "--config", str(args.config)]
                if action == "robot":
                    command += ["--side", choice("Arm", ("left", "right"), "right")]
                if args.execute:
                    command.append("--execute")
                subprocess.call(command)
            elif action == "calibrate-top":
                run_calibration_action(args.calibration_python.expanduser().absolute(), args.execute)
            elif action == "preview-cameras":
                command = camera_window_command(camera_devices(), preview_only=True)
                print(shlex.join(command), flush=True)
                if args.execute:
                    subprocess.call(command)
            else:
                run_data_action(action, args.training_python.expanduser().absolute(), args.execute)
        except Cancelled:
            continue
        except (EOFError, KeyboardInterrupt):
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Action stopped: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
