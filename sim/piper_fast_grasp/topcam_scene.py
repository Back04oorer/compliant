"""Preview or export the calibrated NERO scene without using any hardware."""
import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .env import VerticalLift20Env
from .model import DESCRIPTION, D435_20261214, assemble_scene


def export_scene(env, output):
    """Write stand-alone MJCF, meshes and a settled home keyframe to a new directory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets = output / 'assets'
    assets.mkdir()
    root = assemble_scene(D435_20261214, gravity_compensated=env.gravity_compensated)
    if env.gravity_compensated:
        # Preserve the contact solver and full precision of the fitted actuator parameters.
        m = env.model
        root.find('option').set('noslip_iterations', str(m.opt.noslip_iterations))
        for i, (arm, dof) in enumerate(zip(env.arm, env.dofs), 1):
            actuator = root.find(f"actuator/position[@joint='joint{i}']")
            actuator.set('kp', str(m.actuator_gainprm[arm, 0]))
            actuator.set('kv', str(-m.actuator_biasprm[arm, 2]))
            joint = root.find(f".//joint[@name='joint{i}']")
            joint.set('armature', str(m.dof_armature[dof]))
            joint.set('frictionloss', str(m.dof_frictionloss[dof]))
    for mesh in root.findall('asset/mesh[@file]'):
        source = Path(mesh.get('file'))
        dest = assets / source.name
        if dest.exists():
            raise ValueError(f'Duplicate asset name: {source.name}')
        shutil.copyfile(source, dest)
        mesh.set('file', dest.relative_to(output).as_posix())
    shutil.copyfile(DESCRIPTION / 'LICENSE', assets / 'NERO-LICENSE.txt')
    key = ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='home')
    for field in ('qpos', 'qvel', 'ctrl'):
        key.set(field, ' '.join(map(str, getattr(env.data, field))))
    ET.indent(root)
    path = output / 'scene.xml'
    ET.ElementTree(root).write(path, encoding='utf-8')
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.cam_xpos, env.data.cam_xpos)
    np.testing.assert_allclose(data.cam_xmat, env.data.cam_xmat)
    np.testing.assert_allclose(data.qpos, env.data.qpos)
    for field in ('body_gravcomp', 'actuator_gainprm', 'actuator_biasprm', 'dof_armature', 'dof_frictionloss'):
        np.testing.assert_allclose(getattr(model, field), getattr(env.model, field))
    return path


def mit_preview(checkpoint, seed, gripper, fit):
    """Simulate the exported policy once at its control rate, then replay the same poses."""
    from .mit_student import FIT_SHA256, TOPCAM_SCENE, digest, load
    from .train_mit_student import Plant, complete, rollout

    actor = load(checkpoint)
    if actor.scene_name != TOPCAM_SCENE or digest(fit) != FIT_SHA256:
        raise ValueError('Expected a 2026-12-14 TopCam policy and its identified arm fit')
    env = Plant(actor.control_hz, actor.scene_name, gripper_config=gripper)
    env.apply_arm_fit(json.loads(fit.read_text())['parameters'])
    trace = BytesIO()
    row, _ = rollout(env, actor, dict(seed=seed), trace=trace)
    if not row['steps']:
        raise ValueError(row['blocked'] or 'No actions recorded')
    row.update(success=complete(row), checkpoint_sha256=digest(checkpoint), control_hz=actor.control_hz)
    trace.seek(0)
    with np.load(trace) as frames:
        poses = np.vstack((frames['qpos'], env.data.qpos))
    env.reset(seed=seed)
    np.testing.assert_array_equal(env.data.qpos, poses[0])
    return env, poses, trace.getvalue(), row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, help='Export a standalone scene instead of opening a viewer')
    parser.add_argument('--camera', choices=('grasp_top', 'grasp_detail'), default='grasp_top')
    parser.add_argument('--mit-policy', type=Path, help='Run a trained MIT policy in the calibrated scene')
    parser.add_argument('--seed', type=int, default=214000)
    parser.add_argument('--fit', type=Path, default=Path('outputs/mit_sysid/next_20261214_121443/fit.json'))
    parser.add_argument('--gripper', type=Path, default=Path('outputs/mit_sysid/grasp_open_first_121443/legion/student_right_gripper.json'))
    args = parser.parse_args()
    if args.mit_policy:
        env, poses, trace, row = mit_preview(args.mit_policy, args.seed, args.gripper, args.fit)
        print(json.dumps(row, ensure_ascii=False))
    else:
        env = VerticalLift20Env(scene=D435_20261214)
        env.reset(options={'box_xy_yaw': [*env.layout_center, 0.]})
    with closing(env):
        if args.export:
            print(export_scene(env, args.export))
            if args.mit_policy:
                (args.export/'rollout.npz').write_bytes(trace)
                (args.export/'metrics.json').write_text(json.dumps(row, ensure_ascii=False, indent=2)+'\n')
            return

        import mujoco.viewer as viewer
        with viewer.launch_passive(env.model, env.data) as view:
            with view.lock():
                view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                view.cam.fixedcamid = env.model.camera(args.camera).id
            start = time.monotonic()
            while view.is_running():
                if args.mit_policy:
                    frame = int((time.monotonic()-start)*env.control_hz) % (len(poses)+env.control_hz)
                    with view.lock():
                        env.data.qpos[:] = poses[min(frame, len(poses)-1)]
                        mujoco.mj_forward(env.model, env.data)
                view.sync()
                time.sleep(.002 if args.mit_policy else 1 / 60)


if __name__ == '__main__':
    main()
