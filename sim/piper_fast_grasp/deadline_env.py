"""Two-second MuJoCo experiment for the black cube. Uses measured-state IK."""
import mujoco
import numpy as np

from .measured_control import PERIOD
from .measured_ppo import MeasuredCubeEnv
from .model import ARM_KD, ARM_KP


class DeadlineCubeEnv(MeasuredCubeEnv):
    episode_steps = 100
    reward_name = 'lift20_vertical_xy_timed_hold'
    cartesian_scale = 1.6
    joint_speed = 3.
    servo_lead = 1.

    def __init__(self):
        super().__init__()
        self.velocity_feedforward = np.asarray(ARM_KD)/np.asarray(ARM_KP)

    def reset(self, **kwargs):
        self.first_height_s = None
        self.table_touch = False
        self.best_hold_s = 0.
        return super().reset(**kwargs)

    def ik_velocity(self, action):
        ref, data = self.reference, self.data
        ref.qpos[:] = data.qpos
        mujoco.mj_forward(self.model, ref)
        scaled = action.copy()
        scaled[:4] *= self.cartesian_scale
        width = 2*self._command(scaled)
        dq = ref.qpos[self.qa] - data.qpos[self.qa]
        velocity = dq/PERIOD
        velocity *= min(1., self.joint_speed/max(1e-9, max(abs(velocity))))
        return velocity, width

    def _action_goal(self, action):
        velocity, width = self.ik_velocity(action)
        ref, data = self.reference, self.data
        # Compensate the simulated position actuator's velocity damping.
        ref.qpos[self.qa] = np.clip(data.qpos[self.qa] + velocity*(
            PERIOD+self.servo_lead*self.velocity_feedforward), *self.limits)
        return width/2

    def _contacts(self):
        grip, supported, load = super()._contacts()
        if self.first_height_s is None and grip and not supported:
            if self.data.body(self.box_body).xpos[2]-self.start_z >= self.lift_target:
                self.first_height_s = float(self.data.time-self.start_time)
        if not self.table_touch:
            pairs = self.data.contact.geom
            touching = np.any(pairs == self.table, axis=1) & ~np.any(pairs == self.box, axis=1)
            self.table_touch = bool(np.any(touching))
        return grip, supported, load

    def step(self, action):
        old_hold = self.hold_time
        obs, reward, term, trunc, info = super().step(action)
        self.best_hold_s = max(self.best_hold_s, self.hold_time)
        reward += 2*(self.hold_time-old_hold) - PERIOD*.15
        if info['success'] and round(info['elapsed_s'], 6) >= 2.:
            info['success'] = False
            reward -= 2.25
        return obs, reward, term, trunc, info


class SteadyCubeEnv(DeadlineCubeEnv):
    """Contact-solver comparison profile. Optimize stillness after attaining the height."""
    reward_name = 'timed_world_hold'
    hold_seconds = np.inf

    def __init__(self):
        super().__init__()
        self.model.opt.noslip_iterations = 16

    def reset(self, **kwargs):
        self.world_min = self.world_max = None
        self.still_duration = 0.
        self.finish_s = None
        return super().reset(**kwargs)

    def _contacts(self):
        grip, supported, load = super()._contacts()
        center = self.data.body(self.box_body).xpos
        if grip and not supported and center[2]-self.start_z >= self.lift_target:
            if self.world_min is not None:
                self.world_min = np.minimum(self.world_min, center)
                self.world_max = np.maximum(self.world_max, center)
            if self.world_min is None or np.linalg.norm(self.world_max-self.world_min) > .003:
                self.world_min = self.world_max = center.copy()
                self.still_duration = 0.
            self.still_duration += self.model.opt.timestep
            if (self.finish_s is None and self.still_duration >= 1.+self.model.opt.timestep-1e-10
                    and self.hold_time >= 1.-1e-10):
                self.finish_s = round(self.data.time-self.start_time,6)
        else:
            self.world_min = self.world_max = None
            self.still_duration = 0.
        return grip, supported, load

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        reward += min(1., self.still_duration)*.08
        if self.finish_s is not None and self.finish_s < 2. and not self.table_touch:
            term, trunc, self.done = True, False, True
            info['success'] = True
            reward += 2.25
        return obs, reward, term, trunc, info


def spatial_observation(env, raw):
    """Express the measured pose, FK and twist in task coordinates. No action modification."""
    cube = raw[:3]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, raw[3:7].astype(float))
    axes = rotation.reshape(3, 3)
    horizontal = axes[:, np.argmin(abs(axes[2]))]
    tip = env.data.site_xpos[env.tip]
    tip_axes = env.data.site_xmat[env.tip].reshape(3, 3)
    axis = -tip_axes[:, 0]
    yaw = np.arctan2(horizontal[1],horizontal[0])-np.arctan2(axis[1],axis[0])
    twist = np.empty(6)
    mujoco.mj_objectVelocity(env.model,env.data,mujoco.mjtObj.mjOBJ_SITE,env.tip,twist,0)
    origin = np.r_[env.layout_center, env.surface]
    return np.r_[10*(cube-tip),10*(cube-origin),10*(tip-origin),twist[3:],
                 np.sin(4*yaw),np.cos(4*yaw),10*(raw[21]-raw[22]),raw[24]/10,
                 raw[7:14]-env.start_joints,tip_axes[:2,2]].astype('f')


class SpatialCubeEnv(SteadyCubeEnv):
    def _observe(self):
        return spatial_observation(self,super()._observe())
