"""Render synchronized, side-by-side IK and RL clips with a shared camera and target."""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .env import FastGraspEnv

W, H = 480, 360
TARGET, ACTUAL = (232, 224, 35), (36, 146, 255)  # OpenCV BGR


def render(directory):
    env = FastGraspEnv()
    camera = env.model.camera('grasp_detail')
    eye = np.array([.64, -.81, .47])
    backward = eye - [.23, 0., .20]
    backward /= np.linalg.norm(backward)
    right = np.cross([0., 0., 1.], backward)
    right /= np.linalg.norm(right)
    camera.pos[:] = eye
    mujoco.mju_mat2Quat(camera.quat, np.column_stack((right, np.cross(backward, right), backward)).ravel())
    camera.fovy[0] = 37
    mujoco.mj_forward(env.model, env.data)
    rotation = env.data.cam_xmat[camera.id].reshape(3, 3).copy()
    focal = H / (2*np.tan(np.deg2rad(camera.fovy[0])/2))

    def project(points):
        local = (points-eye) @ rotation
        return np.rint([W/2-.5-focal*local[:, 0]/local[:, 2],
                        H/2-.5+focal*local[:, 1]/local[:, 2]]).T.astype('int32').copy()

    with np.load(directory/'paired_traces.npz') as data:
        traces = {name:data[name] for name in data.files}
    with mujoco.Renderer(env.model, height=H, width=W) as renderer:
        for case, source_id in enumerate(traces['source_ids']):
            filename = f'case_{case+1:02d}'
            temp = directory/(filename+'.tmp.webm')
            video = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'VP80'), 25, (2*W, H))
            if not video.isOpened():
                raise RuntimeError('Could not open VP8 encoder')
            goals = project(traces['target'][case, :, :3])
            dots = {m:project(traces[m+'_tcp'][case]) for m in ('ik', 'rl')}
            try:
                for i in range(1, len(goals), 2):
                    views = []
                    for method, label in [('ik', 'IK'), ('rl', 'RL / 03')]:
                        env.data.qpos[:] = traces[method+'_qpos'][case, i]
                        mujoco.mj_forward(env.model, env.data)
                        renderer.update_scene(env.data, camera='grasp_detail')
                        frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                        cv2.polylines(frame, [goals[:141:2].copy()], False, (130, 117, 70), 1, cv2.LINE_AA)
                        trail = dots[method][max(0,i-25):i+1]
                        cv2.polylines(frame, [trail], False, ACTUAL, 1, cv2.LINE_AA)
                        cv2.circle(frame, tuple(goals[i]), 7, TARGET, 2, cv2.LINE_AA)
                        cv2.circle(frame, tuple(trail[-1]), 3, ACTUAL, -1, cv2.LINE_AA)
                        error = traces[method+'_error'][case, i, 0]
                        cv2.rectangle(frame, (0, 0), (W, 35), (26, 37, 34), -1)
                        cv2.putText(frame, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .65,
                                    (245, 248, 246), 1, cv2.LINE_AA)
                        cv2.putText(frame, f'{error:.1f} mm', (W-103, 24),
                                    cv2.FONT_HERSHEY_SIMPLEX, .61, ACTUAL, 1, cv2.LINE_AA)
                        views.append(frame)
                    video.write(np.hstack(views))
            finally:
                video.release()
            temp.replace(directory/(filename+'.webm'))
            print('Rendered', case+1, 'source', source_id, flush=True)
    env.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    render(p.parse_args().directory)
