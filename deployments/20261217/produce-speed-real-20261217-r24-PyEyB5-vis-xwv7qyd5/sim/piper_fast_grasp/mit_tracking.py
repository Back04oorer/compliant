"""Shared TopCam pose prior and acceptance test for RGB-D simulation and deployment."""
from types import SimpleNamespace

import mujoco
import numpy as np

from .mit_student import tip_kinematics


def jaw_center_at(env, q, width):
    env.reference.qpos[env.qa] = q
    env.reference.qpos[env.fingers] = [width/2, -width/2]
    tip_kinematics(env)
    return env.reference.site_xpos[env.tip].copy()


def motion_seed(previous, rotation, delta, width):
    """Shift only the refiner's initial guess during lift. Never publish this as a measurement."""
    if delta[2] <= 0 or not .035 <= width <= .045:
        return previous
    guess = previous.clone()
    guess[..., :3, 3] += guess.new_tensor(rotation.T @ delta)
    return guess


def predict_seed(previous, rotation, last_tip, tip, width):
    if last_tip is None:
        return previous, None
    displacement = tip-last_tip
    guess = motion_seed(previous, rotation, displacement, width)
    return guess, displacement if guess is not previous else None


def check_tracking(pose, previous, displacement=None):
    expected = previous[:3] if displacement is None else previous[:3]+displacement
    if np.linalg.norm(pose[:3]-expected) > .035:
        raise ValueError("方块跟踪位置残差超过 35 mm")


class CameraFeedback:
    """Vision has private FK scratch space. Never race the policy's IK reference."""
    def __init__(self, env, timeline):
        self.timeline = timeline
        self.env = SimpleNamespace(model=env.model, reference=mujoco.MjData(env.model),
                                   qa=env.qa, fingers=env.fingers, tip=env.tip)

    def at(self, stamp):
        q, width = self.timeline.at(stamp)
        return jaw_center_at(self.env, q, width), width
