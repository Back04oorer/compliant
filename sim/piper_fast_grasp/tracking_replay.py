"""Render the saved held-out TCP tracking episode for the training dashboard."""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .env import FastGraspEnv


def render(directory):
    with np.load(directory/'tracking_rollout.npz') as trace:
        poses, targets = trace['qpos'], trace['target']
    env = FastGraspEnv()
    tmp = directory/'tracking.tmp.webm'
    video = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'VP80'), 50, (960, 360))
    if not video.isOpened():
        raise RuntimeError('Cannot encode VP8 dashboard replay')
    try:
        with mujoco.Renderer(env.model, height=360, width=480) as renderer:
            for pose, target in zip(poses, targets, strict=True):
                env.data.qpos[:] = pose
                mujoco.mj_forward(env.model, env.data)
                views = []
                for name in ('grasp_detail', 'grasp_top'):
                    renderer.update_scene(env.data, camera=name)
                    frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    camera = env.model.camera(name)
                    rot = env.data.cam_xmat[camera.id].reshape(3, 3)
                    focal = 180 / np.tan(np.deg2rad(camera.fovy[0]) / 2)
                    for point, color, radius in ((target, (220, 225, 0), 8),
                                                 (env.data.site_xpos[env.tip], (0, 145, 255), 3)):
                        x, y, z = (point - env.data.cam_xpos[camera.id]) @ rot
                        pixel = (round(239.5 - focal*x/z), round(179.5 + focal*y/z))
                        cv2.circle(frame, pixel, radius, color, 2, cv2.LINE_AA)
                    views.append(frame)
                video.write(np.hstack(views))
    finally:
        video.release()
        env.close()
    tmp.replace(directory/'tracking.webm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    render(parser.parse_args().directory)
