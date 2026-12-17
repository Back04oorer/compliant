"""Offline NERO pick of the plastic lemon. No robot driver or policy required."""
import argparse
from contextlib import ExitStack
import json
from queue import SimpleQueue
import subprocess
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .model import D435_20261214, assemble_scene

ASSET = Path(__file__).resolve().parents[1] / 'assets/plastic_lemon'


def lemon_scene():
    """Reuse the calibrated camera, table and robot without box-specific metadata."""
    root = assemble_scene(D435_20261214, gravity_compensated=True)
    root.set('model', 'NERO / plastic lemon')
    props = ET.parse(ASSET/'lemon.xml')
    assets, world = root.find('asset'), root.find('worldbody')
    for parent, selector in [(assets, "mesh[@name='cube_40mm_R3']"),
                             (assets, "material[@name='cube_black']"),
                             (root.find('custom'), "numeric[@name='rounded_box']")]:
        parent.remove(parent.find(selector))
    for asset in props.find('asset'):
        if 'file' in asset.attrib:
            asset.set('file', str(ASSET/asset.get('file')))
        assets.append(asset)
    table = world.find("geom[@name='grasp_table']")
    height = float(table.get('pos').split()[2]) + float(table.get('size').split()[2])
    body = props.find('worldbody/body')
    z = float(body.get('pos').split()[2])
    body.set('pos', f'-.41 0 {height+z}')
    world.remove(world.find("body[@name='box']"))
    world.insert(0, body)
    root.find('option').set('cone', 'elliptic')
    root.find('visual/global').set('offwidth', '960')
    root.find('visual/global').set('offheight', '720')
    ET.SubElement(world, 'camera', name='pick', pos='-.67 -.49 .29',
                  xyaxes='.883 -.469 0 .123 .232 .965', fovy='38')
    return root


def home(root=None):
    if root is None:
        root = lemon_scene()
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    targets = np.r_[model.numeric('home_joints').data, .042, -.042]
    for actuator, target in enumerate(targets):
        joint = model.actuator_trnid[actuator, 0]
        data.qpos[model.jnt_qposadr[joint]] = data.ctrl[actuator] = target
    mujoco.mj_step(model, data, nstep=1200)
    mujoco.mj_forward(model, data)
    return model, data


def pick(model, data, *, target='lemon', closed=.056, offset=(0., 0., 0.), lift=.214):
    """Move via position actuators. Only the scratch IK state is repositioned."""
    ref = mujoco.MjData(model)
    ref.qpos[:] = data.qpos
    arm = model.actuator_trnid[:7, 0]
    pos = model.jnt_qposadr[arm]
    dofs = model.jnt_dofadr[arm]
    tip = model.site('jaw_center').id
    rot = data.site_xmat[tip].reshape(3, 3).copy()
    jac = np.empty((6, model.nv))

    def solve(goal):
        for _ in range(10):
            mujoco.mj_fwdPosition(model, ref)
            current = ref.site_xmat[tip].reshape(3, 3)
            error = np.r_[goal-ref.site_xpos[tip], .5*np.cross(current.T, rot.T).sum(axis=0)]
            if np.linalg.norm(error) < 1e-6:
                return ref.qpos[pos]
            mujoco.mj_jacSite(model, ref, jac[:3], jac[3:], tip)
            ref.qpos[pos] += np.linalg.lstsq(jac[:, dofs], error, rcond=1e-6)[0]
            ref.qpos[pos] = np.clip(ref.qpos[pos], *model.jnt_range[arm].T)
        raise RuntimeError(f'Unreachable {target} demo waypoint {goal} {ref.qpos[pos]}')

    start = data.site_xpos[tip].copy()
    center = data.body(target).xpos + offset
    high = center + [0, 0, lift]
    opening = .084
    # Durations in seconds, targets in world coordinates, total jaw width in m.
    for duration, end, width in [
        (.8, [*center[:2], start[2]], .084), (.8, center, .084),
        (.35, center, closed), (.25, center, closed), (1.4, high, closed),
        (1.25, high, closed)
    ]:
        steps = round(duration / .01)
        for t in np.arange(1, steps+1)/steps:
            u = t*t*(3 - 2*t)
            data.ctrl[:7] = solve((1-u)*start + u*np.asarray(end))
            data.ctrl[7:] = ((1-u)*opening + u*width)*np.array([.5, -.5])
            mujoco.mj_step(model, data, nstep=round(.01/model.opt.timestep))
            mujoco.mj_forward(model, data)
            yield data
        start, opening = np.asarray(end), width


def supports(model, data, target='lemon'):
    """Return the geoms bearing positive normal load against the target body."""
    body = model.body(target).id
    load = np.zeros(6)
    names = set()
    for index, contact in enumerate(data.contact):
        if body in model.geom_bodyid[contact.geom]:
            mujoco.mj_contactForce(model, data, index, load)
            if load[0] > 1e-5:
                other = contact.geom2 if model.geom_bodyid[contact.geom1] == body else contact.geom1
                names.add(model.geom(other).name)
    return names


def run(video=None, *, root=None, target='lemon', **motion):
    model, data = home(root)
    initial = data.body(target).xpos[2]
    records = []
    with ExitStack() as stack:
        if video:
            video = Path(video)
            video.parent.mkdir(parents=True, exist_ok=True)
            renderer = stack.enter_context(mujoco.Renderer(model, 720, 960))
            ffmpeg = Path(sys.executable).with_name('ffmpeg')
            encoder = stack.enter_context(subprocess.Popen([
                str(ffmpeg) if ffmpeg.exists() else 'ffmpeg', '-loglevel', 'error',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x720', '-r', '25',
                '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', '-y', str(video)], stdin=subprocess.PIPE))
        for i, d in enumerate(pick(model, data, target=target, **motion)):
            jaw = d.site('jaw_center')
            center = d.body(target).xpos
            relative = jaw.xmat.reshape(3, 3).T @ (center-jaw.xpos)
            records.append((center[2]-initial, relative, supports(model, d, target)))
            if video and i % 4 == 0:
                renderer.update_scene(d, camera='pick')
                encoder.stdin.write(renderer.render().tobytes())
    if video and encoder.returncode:
        raise RuntimeError('FFmpeg could not write the replay')

    heights, offsets, loads = zip(*records[-100:])
    drift = np.linalg.norm(np.array(offsets)-offsets[0], axis=1)
    return dict(final_lift_mm=round(records[-1][0]*1000, 3),
                last_second_min_lift_mm=round(min(heights)*1000, 3),
                last_second_max_drift_mm=round(max(drift)*1000, 3),
                two_fingers_only=all(x == {'gripper_link1', 'gripper_link2'} for x in loads))


def preview_camera(cam, model, data, preset, target='lemon'):
    if preset == '4':
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera('grasp_top').id
        return
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if preset == '2':
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = model.body(target).id
        cam.lookat[:] = data.body(target).xpos
        cam.distance = .18 if target == 'lemon' else .30
        cam.azimuth, cam.elevation = 76, -26
    elif preset == '3':
        cam.lookat[:] = [-.19, 0, .21]
        cam.distance, cam.azimuth, cam.elevation = .98, 52, -23
    elif target != 'lemon':
        cam.lookat[:] = [-.425, 0, .105]
        cam.distance, cam.azimuth, cam.elevation = .48, 77, -36
    else:
        cam.lookat[:] = [-.41, 0, .132]
        cam.distance, cam.azimuth, cam.elevation = .48, 56, -23


def preview(root=None, motions=None, target='lemon'):
    """Inspect the settled scene, or play the recorded pick at real time."""
    import mujoco.viewer as viewer

    model, data = home(root)
    tracks = {}
    for name, motion in (motions or {'lemon': {}}).items():
        trial = mujoco.MjData(model)
        mujoco.mj_copyData(trial, model, data)
        tracks[name] = [trial.qpos.copy()]
        tracks[name].extend(d.qpos.copy() for d in pick(model, trial, target=name, **motion))
    frames = tracks[target]
    shortcuts = {ord(name[0].upper()): name for name in tracks}
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    keys = SimpleQueue()
    with viewer.launch_passive(model, data, key_callback=keys.put,
                               show_left_ui=False, show_right_ui=False) as view:
        keys.put(ord('1'))
        frame, playing = 0, False
        start = time.monotonic()
        label = None
        print('NERO preview ready:', ', '.join(tracks), flush=True)
        while view.is_running():
            now = time.monotonic()
            with view.lock():
                while not keys.empty():
                    key = keys.get()
                    if ord('1') <= key <= ord('4'):
                        preview_camera(view.cam, model, data, chr(key), target)
                    elif key in shortcuts and len(tracks) > 1:
                        target = shortcuts[key]
                        frames = tracks[target]
                        frame, playing = 0, False
                        preview_camera(view.cam, model, data, '1', target)
                    elif key == ord('R'):
                        frame, playing = 0, False
                    elif key == ord(' '):
                        if frame == len(frames)-1:
                            frame = 0
                        playing = not playing
                        start = now - frame*.01
                if playing:
                    frame = min(round((now-start)*100), len(frames)-1)
                    playing = frame < len(frames)-1
                data.qpos[:] = frames[frame]
                data.time = frame*.01
                mujoco.mj_forward(model, data)
            if len(tracks) > 1 and label != target:
                label = target
                choices = '    '.join(f'{chr(k)}  {v}' for k, v in shortcuts.items())
                view.set_texts((None, None, f'Pick  /  {target.upper()}\n{choices}',
                                'Space  play / pause\nR  reset'))
            view.sync()
            time.sleep(1/60 if playing else 1/30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--video', type=Path, help='Optional MP4 replay (requires FFmpeg and rendering)')
    mode.add_argument('--view', action='store_true', help='Interactive MuJoCo preview (Space, R, 1-4)')
    args = parser.parse_args()
    if args.view:
        preview()
    else:
        print(json.dumps(run(args.video), indent=2))
