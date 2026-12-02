"""A low-rate live camera and progress file for the read-only training dashboard."""
import json
from time import monotonic, time

import cv2
import gymnasium as gym
import mujoco
from stable_baselines3.common.callbacks import BaseCallback

from .env import FastGraspEnv


def write_status(output, phase, steps, **extra):
    tmp = output/'progress.tmp'
    tmp.write_text(json.dumps(dict(phase=phase, steps=steps, updated=time(), **extra)))
    tmp.replace(output/'progress.json')


class LiveCamera(gym.Wrapper):
    def __init__(self, output, critic_pose):
        super().__init__(FastGraspEnv(start='home', critic_pose=critic_pose))
        self.output = output
        self.next_frame = 0.
        self.camera = None

    def step(self, action):
        result = self.env.step(action)
        now = monotonic()
        if now >= self.next_frame:
            if self.camera is None:
                self.camera = mujoco.Renderer(self.env.model, height=360, width=480)
            self.camera.update_scene(self.env.data, camera='grasp_detail')
            self.camera.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            frame = cv2.cvtColor(self.camera.render(), cv2.COLOR_RGB2BGR)
            tmp = self.output/'frame.tmp.jpg'
            if cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 78]):
                tmp.replace(self.output/'frame.jpg')
            self.next_frame = now + .3
        return result

    def close(self):
        if self.camera is not None:
            self.camera.close()
        super().close()


class LiveProgress(BaseCallback):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def _on_training_start(self):
        self.initial = self.num_timesteps
        self.started = monotonic()
        self.last_checkpoint = self.initial

    def _on_rollout_start(self):
        steps = self.model.num_timesteps
        if steps - self.last_checkpoint >= 65_536:
            tmp = self.output/'latest.tmp.zip'
            self.model.save(tmp)
            tmp.replace(self.output/'latest.zip')
            self.last_checkpoint = steps
        elapsed = max(.001, monotonic() - self.started)
        write_status(self.output, 'training', steps, rate=(steps-self.initial)/elapsed)

    def _on_step(self):
        return True
