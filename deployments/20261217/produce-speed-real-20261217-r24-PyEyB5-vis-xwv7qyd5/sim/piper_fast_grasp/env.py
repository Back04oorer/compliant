"""Tabletop grasping with the seven-axis NERO and parallel AGX gripper."""
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


from .model import ARM_KP, SCENE, build_model

ROOT = Path(__file__).resolve().parents[2]
HOME = [-1.101528, -.750821, -1.700097, 1.803568, 2.517142, -.517737, -1.273853]
NEAR = [2.437432, .838382, 1.15156, 1.641561, 2.580567, -.58557, -1.138446]
DT = .02
LIFT = .05
HOLD = .25


class FastGraspEnv(gym.Env):
    control_hz = 50

    @property
    def period(self):
        return 1. / self.control_hz

    hold_seconds = HOLD
    episode_steps = 200
    lift_target = LIFT
    measure_grasp = False
    require_inner_contact = False
    liftoff_reward = False
    gravity_compensated = False
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, scene=SCENE, render_mode=None, start='home'):
        super().__init__()
        if start not in ('home', 'near'):
            raise ValueError('start must be home or near')
        self.start = start
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Supported render mode: rgb_array')
        self.render_mode = render_mode
        self.model, self.surface = build_model(Path(scene), gravity_compensated=self.gravity_compensated)
        self.data = mujoco.MjData(self.model)
        self.reference = mujoco.MjData(self.model)
        m = self.model
        joints = [m.joint(f'joint{i}') for i in range(1, 8)]
        self.qa = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.limits = np.array([j.range for j in joints]).T
        self.arm = [m.actuator(f'joint{i}').id for i in range(1, 8)]
        self.jaws = [m.actuator(f'gripper_joint{i}').id for i in (1, 2)]
        self.fingers = [m.joint(f'gripper_joint{i}').qposadr[0] for i in (1, 2)]
        self.kp = m.actuator_gainprm[self.arm, 0].copy()
        self.tip = m.site('jaw_center').id
        self.box = m.geom('grasp_box').id
        self.pad_sites = [m.site(f'inner_pad{i}').id for i in range(2)]
        self.box_body = m.geom_bodyid[self.box]
        shape_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, 'rounded_box')
        if shape_id >= 0:
            shape = m.numeric(shape_id).data
            self.box_half_extents, self.corner_radius = shape[:3].copy(), float(shape[3])
        else:
            self.box_half_extents, self.corner_radius = m.geom_size[self.box].copy(), 0.
        x, y = self.box_half_extents[:2] + .003
        # Each row is a valid target for the first pad; the second takes its opposite.
        self.face_targets = np.array([[x, 0, 0], [-x, 0, 0], [0, y, 0], [0, -y, 0]])
        self.table = m.geom('grasp_table').id
        box_adr = m.joint('box_free').qposadr[0]
        self.layout_center = m.qpos0[box_adr:box_adr+2].copy()
        self.layout_half_span = np.array([.025, .045]) if start == 'home' else np.array([.012, .012])
        self.xy_min = self.layout_center - [.15, .17]
        self.xy_max = self.layout_center + [.16, .17]
        home_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, 'home_joints')
        self.start_joints = (m.numeric(home_id).data.copy() if home_id >= 0
                             else HOME if start == 'home' else NEAR)
        self.pads = [m.geom(f'gripper_link{i}').id for i in (1, 2)]
        self.action_space = spaces.Box(-1., 1., (5,), np.float32)
        # World-frame box xyz and quaternion (wxyz), followed by arm and gripper state.
        self.observation_space = spaces.Box(-np.inf, np.inf, (25,), np.float32)
        self.renderer = None
        self.done = True

    def apply_arm_fit(self, parameters):
        """Install an offline seven-axis fit before reset, preserving object and jaw physics.

        Keep the controller's velocity lead unchanged. The Kp used to convert
        bias torque to a position offset must match the actuator itself.
        """
        if not self.done:
            raise RuntimeError("Apply arm dynamics between episodes")
        kp, kv, inertia, friction = [np.asarray(parameters[key], dtype=float)
                                     for key in ('kp', 'kv', 'armature', 'frictionloss')]
        for x in (kp, kv, inertia, friction):
            if x.shape != (7,) or not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("Expected seven finite nonnegative values per arm parameter")
        if np.any(kp == 0):
            raise ValueError("Position gains must be positive")
        if not 0 <= float(parameters['delay_ms']) < 1e-6:
            raise ValueError("This grasp environment requires a zero-delay fit")
        m = self.model
        m.actuator_gainprm[self.arm, 0] = kp
        m.actuator_biasprm[self.arm, 1] = -kp
        m.actuator_biasprm[self.arm, 2] = -kv
        m.dof_armature[self.dofs] = inertia
        m.dof_frictionloss[self.dofs] = friction
        mujoco.mj_setConst(m, self.data)
        self.kp = kp.copy()

    def _observe(self):
        d = self.data
        return np.concatenate((d.joint('box_free').qpos, d.qpos[self.qa], d.qvel[self.dofs],
                               d.qpos[self.fingers], d.actuator_force[self.jaws])).astype(np.float32)

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=120, width=160)
        self.renderer.update_scene(self.data, camera='grasp_top')
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        d.qpos[self.qa] = self.start_joints
        d.qpos[self.fingers] = [.038, -.038]
        q = d.joint('box_free').qpos
        if options and 'box_xy_yaw' in options:
            pose = np.asarray(options['box_xy_yaw'], dtype=float)
            if pose.shape != (3,) or not np.isfinite(pose).all():
                raise ValueError('Expected finite box x, y and yaw')
            q[:2], yaw = pose[:2], pose[2]
        else:
            spread = self.layout_half_span
            scale = (options or {}).get("layout_scale", 1.)
            q[:2] = self.layout_center + scale*self.np_random.uniform(-spread, spread)
            yaw = scale*self.np_random.uniform(-np.pi/4, np.pi/4)
        self.initial_box_xy_yaw = [float(q[0]), float(q[1]), float(yaw)]
        q[3:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(m, d)
        d.ctrl[self.jaws] = [.038, -.038]
        self._arm_control(d.qpos[self.qa])
        mujoco.mj_step(m, d, nstep=60)
        mujoco.mj_forward(m, d)
        self.reference.qpos[:] = d.qpos
        mujoco.mj_forward(m, self.reference)
        self.start_z = float(d.body('box').xpos[2])
        self.start_distance = max(self._alignment_error(), .001)
        self.best_distance, self.best_lift = self.start_distance, 0.
        self.grip_duration = 0.
        self.first_grasp_s = None
        self.first_liftoff_s = None
        self.grasp_xy = None
        self.max_airborne_drift = 0.
        self.start_time = d.time
        self.touched_both = False
        self.anchor, self.hold_time = None, 0.
        self.jaw_target = .038
        self.steps, self.done = 0, False
        return self._observe(), {}

    def _arm_control(self, target):
        if not self.gravity_compensated:
            target = target + self.data.qfrc_bias[self.dofs]/self.kp
        self.data.ctrl[self.arm] = target

    def _alignment_error(self):
        box = self.data.body(self.box_body)
        pads = (self.data.site_xpos[self.pad_sites] - box.xpos) @ box.xmat.reshape(3, 3)
        first = np.linalg.norm(pads[0] - self.face_targets, axis=1)
        second = np.linalg.norm(pads[1] + self.face_targets, axis=1)
        return float(np.min((first + second) / 2))

    def _command(self, action):
        r, m = self.reference, self.model
        pos, rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, r, pos, rot, self.tip)
        jac = np.vstack((pos[:, self.dofs], rot[:, self.dofs]))
        # Hold top-down tilt; yaw and world-frame xyz come from the action.
        tilt = np.cross(r.site_xmat[self.tip].reshape(3, 3)[:, 2], [0., 0., -1.])
        delta = np.r_[action[:3]*.008, tilt[:2]*.3, action[3]*.035]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .001*np.eye(6), delta)
        r.qpos[self.qa] = np.clip(r.qpos[self.qa] + np.clip(dq, -.055, .055), *self.limits)
        mujoco.mj_kinematics(m, r)
        mujoco.mj_comPos(m, r)
        return .025*(action[4]+1)

    def _action_goal(self, action):
        return self._command(action)

    def _on_inner_pad(self, finger, contact):
        # Both URDF fingers have their flat gripping face at local z=0,
        # with the outward normal along local -Z. The sites are at (0,-.009,0).
        site = self.pad_sites[finger]
        rot = self.data.site_xmat[site].reshape(3, 3)
        sign = 1 if contact.geom1 == self.pads[finger] else -1
        if sign * (contact.frame[:3] @ rot[:, 2]) > -0.8660254:  # 30 degrees
            return False
        x, y, z = (contact.pos - self.data.site_xpos[site]) @ rot
        y -= .009  # site frame to URDF finger frame
        # Piecewise-linear outline of the z=0 face on the AGX collision mesh.
        tol = .0015  # contact midpoint can lie below a penetrating surface
        half_width = min(.010 - .3073*y, .01169 - .2257*(y+.0055))
        return abs(z) <= tol and -.01002-tol <= y <= tol and abs(x) <= half_width+tol

    def _contacts(self):
        d = self.data
        loads = np.zeros(2)
        grip_loads = np.zeros(2) if self.require_inner_contact else loads
        other_support, table_load, arm_box_load = False, 0., 0.
        wrench = np.zeros(6)
        for i, c in enumerate(d.contact):
            a, b = c.geom1, c.geom2
            mujoco.mj_contactForce(self.model, d, i, wrench)
            normal = max(0., wrench[0])
            if self.box in (a, b):
                other = b if a == self.box else a
                if other in self.pads:
                    finger = self.pads.index(other)
                    loads[finger] += normal
                    if self.require_inner_contact and normal > 0:
                        if self._on_inner_pad(finger, c):
                            grip_loads[finger] += normal
                        elif normal > .01:
                            other_support = True
                else:
                    other_support = other_support or bool(normal > .01)
                    if other != self.table:
                        arm_box_load += normal
            if self.table in (a, b) and self.box not in (a, b):
                table_load += normal
        return bool(np.min(grip_loads) > .05), other_support, float(max(max(loads), table_load, arm_box_load))

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset before stepping a new episode')
        a = np.asarray(action, dtype=float)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError('Expected five finite action values')
        jaw_goal = self._action_goal(np.clip(a, -1., 1.))
        m, d = self.model, self.data
        h = m.opt.timestep
        peak, excess, lift = 0., 0., 0.
        success = False
        for _ in range(round(self.period/h)):
            self._arm_control(self.reference.qpos[self.qa])
            self.jaw_target += np.clip(jaw_goal-self.jaw_target, -.08*h, .08*h)
            d.ctrl[self.jaws] = [self.jaw_target, -self.jaw_target]
            mujoco.mj_step(m, d)
            grip, supported, load = self._contacts()
            if self.measure_grasp:
                self.grip_duration = self.grip_duration + h if grip else 0.
                if self.first_grasp_s is None and self.grip_duration >= .06:
                    self.first_grasp_s = float(d.time - self.start_time)
                    self.grasp_xy = d.geom_xpos[self.box, :2].copy()
            self.touched_both |= grip
            peak = max(peak, load)
            excess += max(0., load-8.)*h
            box = d.body('box').xpos
            height = box[2]-self.start_z
            if grip and not supported:
                lift = max(lift, min(height, self.lift_target))
                if (self.liftoff_reward and self.first_liftoff_s is None
                        and self.grip_duration >= .06):
                    # Vertical projection of the oriented box half-extents.
                    up = np.abs(d.xmat[self.box_body, 6:9])
                    z_extent = up @ (self.box_half_extents - self.corner_radius) + self.corner_radius
                    clearance = d.geom_xpos[self.box, 2] - z_extent - self.surface
                    if clearance >= self.liftoff_m:
                        self.first_liftoff_s = float(d.time - self.start_time)
            if self.first_liftoff_s is not None and grip and not supported:
                self.max_airborne_drift = max(self.max_airborne_drift, float(np.linalg.norm(box[:2] - self.grasp_xy)))
            if grip and not supported and height >= self.lift_target:
                relative = d.site_xmat[self.tip].reshape(3, 3).T @ (box-d.site_xpos[self.tip])
                if self.anchor is None or np.linalg.norm(relative-self.anchor) > .003:
                    self.anchor, self.hold_time = relative, 0.
                self.hold_time += h
            else:
                self.anchor, self.hold_time = None, 0.
            if self.hold_time + 1e-10 >= self.hold_seconds:
                success = True
                break
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError('MuJoCo reported unstable dynamics')
        mujoco.mj_forward(m, d)
        self.steps += 1
        box = d.body('box').xpos
        lost = bool(box[2] < self.surface-.04 or np.any(box[:2] <= self.xy_min) or np.any(box[:2] >= self.xy_max))
        near, high = min(self.best_distance, self._alignment_error()), max(self.best_lift, lift)
        reward = ((self.best_distance-near)/self.start_distance + 2*(high-self.best_lift)/self.lift_target
                  - .3*self.period - .12*excess + 10*success - 3*lost)
        self.best_distance, self.best_lift = near, high
        terminated = success or lost
        truncated = self.steps >= self.episode_steps and not terminated
        self.done = terminated or truncated
        info = dict(success=success, lost=lost, bilateral=grip, supported=supported,
                    touched_both=self.touched_both, best_alignment_m=near, best_lift_m=high,
                    height_m=float(box[2]-self.start_z), hold_s=self.hold_time, peak_load_n=peak)
        if self.done:
            info['initial_box_xy_yaw'] = self.initial_box_xy_yaw
        return self._observe(), float(reward), terminated, truncated, info

class Lift20Env(FastGraspEnv):
    """Fast acquisition followed by a supported 20 cm lift from the settled pose."""
    lift_target = .20
    measure_grasp = True
    require_inner_contact = True
    liftoff_reward = True
    liftoff_m = .01
    contact_bonus = .05
    liftoff_bonus = .20
    reward_name = 'lift20_inner_liftoff_1cm'

    def _reach(self):
        return float(1 - np.tanh(10 * self._alignment_error()))

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.previous_reach = self._reach()
        self.previous_height = 0.
        return obs, info

    def step(self, action):
        previous_time = self.data.time - self.start_time
        awaiting_contact = self.first_grasp_s is None
        awaiting_liftoff = self.first_liftoff_s is None
        obs, _, terminated, truncated, info = super().step(action)
        reach = self._reach()
        height = (float(np.clip(info['height_m'] / self.lift_target, 0, 1))
                  if self.grip_duration >= .06 and not info['supported'] else 0.)
        reward = reach - self.previous_reach + height - self.previous_height
        elapsed = float(self.data.time - self.start_time)
        if awaiting_contact and self.first_grasp_s is not None:
            reward += self.contact_bonus if self.liftoff_reward else .25
        if self.liftoff_reward and awaiting_liftoff and self.first_liftoff_s is not None:
            reward += self.liftoff_bonus
        stop_time = self.first_liftoff_s if self.liftoff_reward else self.first_grasp_s
        charged_s = elapsed - previous_time if stop_time is None else max(0., stop_time - previous_time)
        reward -= charged_s / (200 * DT)
        reward += 2.25 * info['success'] - 3 * info['lost']
        self.previous_height, self.previous_reach = height, reach
        info.update(first_grasp_s=self.first_grasp_s, first_liftoff_s=self.first_liftoff_s, elapsed_s=elapsed)
        return obs, float(reward), terminated, truncated, info

class VerticalLift20Env(Lift20Env):
    """Extra vertical progress and lateral cost after confirmed liftoff."""
    reward_name = 'lift20_vertical_xy'
    drift_deadband = .003
    drift_cost_per_m_s = 20.

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.vertical_progress = 0.
        return obs, info

    def step(self, action):
        previous_time = self.data.time - self.start_time
        obs, reward, terminated, truncated, info = super().step(action)
        airborne = (self.first_liftoff_s is not None and self.grip_duration >= .06
                    and not info['supported'])
        progress = self.previous_height if airborne else 0.
        reward += progress - self.vertical_progress
        self.vertical_progress = progress
        if airborne:
            dt = info['elapsed_s'] - max(previous_time, self.first_liftoff_s)
            drift = np.linalg.norm(self.data.geom_xpos[self.box, :2] - self.grasp_xy)
            reward -= self.drift_cost_per_m_s * max(0., drift - self.drift_deadband) * dt
        return obs, float(reward), terminated, truncated, info
