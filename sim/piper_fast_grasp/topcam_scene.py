"""Preview or export the calibrated NERO scene without using any hardware."""
import argparse
from contextlib import closing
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
    root = assemble_scene(D435_20261214)
    for mesh in root.findall('asset/mesh[@file]'):
        source = Path(mesh.get('file'))
        dest = assets / source.name
        if dest.exists():
            raise ValueError(f'Duplicate asset name: {source.name}')
        shutil.copyfile(source, dest)
        mesh.set('file', dest.relative_to(output).as_posix())
    shutil.copyfile(DESCRIPTION / 'LICENSE', assets / 'NERO-LICENSE.txt')
    key = ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='home')
    for field in ('qpos', 'ctrl'):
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
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, help='Export a standalone scene instead of opening a viewer')
    parser.add_argument('--camera', choices=('grasp_top', 'grasp_detail'), default='grasp_top')
    args = parser.parse_args()
    with closing(VerticalLift20Env(scene=D435_20261214)) as env:
        env.reset(options={'box_xy_yaw': [*env.layout_center, 0.]})
        if args.export:
            print(export_scene(env, args.export))
            return

        import mujoco.viewer as viewer
        with viewer.launch_passive(env.model, env.data) as view:
            with view.lock():
                view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                view.cam.fixedcamid = env.model.camera(args.camera).id
            while view.is_running():
                view.sync()
                time.sleep(1 / 60)


if __name__ == '__main__':
    main()
