"""A low-rate live camera and progress file for the read-only training dashboard."""
from time import monotonic

import gymnasium as gym
import mujoco
from stable_baselines3.common.callbacks import BaseCallback

from .env import FastGraspEnv
from .run_record import write_status


def publish_jpeg(output, name, rgb):
    import cv2

    tmp = output/(name+'.tmp.jpg')
    if cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82]):
        tmp.replace(output/(name+'.jpg'))


class LiveCamera(gym.Wrapper):
    def __init__(self, output, env_type=FastGraspEnv):
        super().__init__(env_type(start='home'))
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
            publish_jpeg(self.output, 'frame', self.camera.render())
            publish_jpeg(self.output, 'top', self.env.render())
            self.next_frame = now + .20
        return result

    def close(self):
        if self.camera is not None:
            self.camera.close()
        super().close()


class LiveProgress(BaseCallback):
    def __init__(self, output, phase='training', save_checkpoints=True):
        super().__init__()
        self.output = output
        self.phase = phase
        self.save_checkpoints = save_checkpoints

    def _on_training_start(self):
        self.initial = self.num_timesteps
        self.started = monotonic()
        self.last_checkpoint = self.initial
        self.next_update = 0.
        self.report()

    def _on_rollout_start(self):
        steps = self.model.num_timesteps
        if self.save_checkpoints and steps - self.last_checkpoint >= 65_536:
            tmp = self.output/'latest.tmp.zip'
            self.model.save(tmp)
            tmp.replace(self.output/'latest.zip')
            self.last_checkpoint = steps

    def report(self):
        now = monotonic()
        elapsed = max(.001, now-self.started)
        write_status(self.output, self.phase, self.num_timesteps, rate=(self.num_timesteps-self.initial)/elapsed)
        self.next_update = now + 1.

    def _on_step(self):
        if monotonic() >= self.next_update:
            self.report()
        return True

    def _on_training_end(self):
        self.report()
