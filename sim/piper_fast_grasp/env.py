"""Tabletop grasping with the v29 reconstructed room and torque-limited PiPER."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'outputs/plug_sim/plug_physics_v29'
HOME = [.18858, 1.78853, -1.44466, .00001, 1.31412, .18857]
NEAR = [0., 2.00466, -1.48553, 0., 1.13887, 0.]
DT = .02
LIFT = .05
HOLD = .25


def build_model(scene):
    xml = scene / 'mujoco/physics_nominal.xml'
    root = ET.parse(xml).getroot()
    world = root.find('worldbody')
    for name in ('Plug', 'Socket'):
        world.remove(world.find(f"body[@name='{name}']"))
    # Preserve the reconstruction on disk; resolve its relative paths in memory.
    compiler = root.find('compiler')
    for key in ('meshdir', 'texturedir'):
        compiler.set(key, str((xml.parent / compiler.get(key)).resolve()))
    asset = root.find('asset')
    for tag, attr in [('mesh', 'mesh'), ('material', 'material'), ('texture', 'texture')]:
        used = {node.get(attr) for node in root.iter() if node.get(attr)}
        for item in asset.findall(tag):
            if item.get('name') not in used:
                asset.remove(item)
    root.find('option').set('timestep', '.001')
    root.find('visual/quality').set('offsamples', '1')
    table = world.find(".//body[@name='Table']")
    surface = float(table.get('pos').split()[2]) + float(table.find('geom').get('size').split()[2])
    table.find('geom').set('name', 'grasp_table')
    for geom in world.findall('.//geom'):
        if '_collision_' in geom.get('name', ''):
            # Independent collision groups for the robot versus box and table.
            geom.set('contype', '8')
            geom.set('conaffinity', '5')
    tool = world.find(".//body[@name='link6']")
    ET.SubElement(tool, 'site', name='jaw_center', pos='.01059 0 .142', size='.001', group='5')
    # Mark the inner pad at jaw-center depth, in each moving finger's local frame.
    for i, name in enumerate(('link7', 'link8')):
        finger = tool.find(f".//body[@name='{name}']")
        ET.SubElement(finger, 'site', name=f'inner_pad{i}', pos='0 -.00879 0', size='.001', group='5')
    box = ET.SubElement(world, 'body', name='box', pos=f'.38 0 {surface+.018}')
    ET.SubElement(box, 'freejoint', name='box_free')
    ET.SubElement(box, 'geom', type='box', name='grasp_box', size='.024 .015 .018',
                  mass='.055', rgba='.95 .32 .06 1', friction='.65 .003 .0001',
                  contype='4', conaffinity='9', condim='4')
    # Rectilinear training view at the fixed reconstructed top camera pose.
    cam = json.loads((scene / 'camera_alignment.json').read_text())['top']
    axes = np.asarray(cam['world_to_camera_rotation'])
    ET.SubElement(world, 'camera', name='grasp_top', fovy='85', pos=' '.join(map(str, cam['position'])),
                  xyaxes=' '.join(map(str, np.r_[axes[0], -axes[1]])))
    ET.SubElement(world, 'camera', name='grasp_detail', pos='.60 -.38 .23',
                  xyaxes='.866 .5 0 -.235 .407 .883', fovy='35')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), surface


class FastGraspEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, scene=SCENE, render_mode=None, start='home', critic_pose=False):
        super().__init__()
        if start not in ('home', 'near'):
            raise ValueError('start must be home or near')
        self.start = start
        self.critic_pose = critic_pose
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Supported render mode: rgb_array')
        self.render_mode = render_mode
        self.model, self.surface = build_model(Path(scene))
        self.data = mujoco.MjData(self.model)
        self.reference = mujoco.MjData(self.model)
        m = self.model
        joints = [m.joint(f'joint{i}') for i in range(1, 7)]
        self.qa = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.limits = np.array([j.range for j in joints]).T
        self.arm = [m.actuator(f'motor{i}').id for i in range(1, 7)]
        self.jaws = [m.actuator(f'finger_motor{i}').id for i in range(2)]
        self.fingers = [m.joint(f'finger{i}').qposadr[0] for i in range(2)]
        # Simulation impedance, with the v29 actuator torque limits.
        self.kp = np.array([85., 110., 95., 24., 24., 15.])
        m.actuator_gainprm[self.arm, 0] = self.kp
        m.actuator_biasprm[self.arm, 1] = -self.kp
        m.actuator_biasprm[self.arm, 2] = -np.array([7., 9., 8., 1.7, 1.7, 1.])
        self.tip = m.site('jaw_center').id
        self.box = m.geom('grasp_box').id
        self.pad_sites = [m.site(f'inner_pad{i}').id for i in range(2)]
        x, y = m.geom_size[self.box, :2] + .003
        # Each row is a valid target for the first pad; the second takes its opposite.
        self.face_targets = np.array([[x, 0, 0], [-x, 0, 0], [0, y, 0], [0, -y, 0]])
        self.table = m.geom('grasp_table').id
        self.pads = [m.geom(f'piper_link{i}_collision_0').id for i in (7, 8)]
        self.action_space = spaces.Box(-1., 1., (5,), np.float32)
        self.observation_space = spaces.Dict({
            'rgb': spaces.Box(0, 255, (120, 160, 3), np.uint8),
            'proprio': spaces.Box(-np.inf, np.inf, (16,), np.float32)})
        if critic_pose:
            self.observation_space['box_pose'] = spaces.Box(-np.inf, np.inf, (7,), np.float32)
        self.renderer = None
        self.done = True

    def _observe(self):
        d = self.data
        obs = {'rgb': self.render(), 'proprio': np.r_[d.qpos[self.qa], d.qvel[self.dofs],
                d.qpos[self.fingers], d.actuator_force[self.jaws]].astype(np.float32)}
        if self.critic_pose:
            obs['box_pose'] = d.joint('box_free').qpos.copy().astype(np.float32)
        return obs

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
        d.qpos[self.qa] = HOME if self.start == 'home' else NEAR
        d.qpos[self.fingers] = .038
        q = d.joint('box_free').qpos
        if options and 'box_xy_yaw' in options:
            pose = np.asarray(options['box_xy_yaw'], dtype=float)
            if pose.shape != (3,) or not np.isfinite(pose).all():
                raise ValueError('Expected finite box x, y and yaw')
            q[:2], yaw = pose[:2], pose[2]
        else:
            spread = np.array([.025, .045]) if self.start == 'home' else np.array([.012, .012])
            q[:2] = [.38, 0.] + self.np_random.uniform(-spread, spread)
            yaw = self.np_random.uniform(-np.pi/4, np.pi/4)
        self.initial_box_xy_yaw = [float(q[0]), float(q[1]), float(yaw)]
        q[3:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(m, d)
        d.ctrl[self.jaws] = .038
        d.ctrl[self.arm] = d.qpos[self.qa] + d.qfrc_bias[self.dofs]/self.kp
        mujoco.mj_step(m, d, nstep=60)
        mujoco.mj_forward(m, d)
        self.reference.qpos[:] = d.qpos
        mujoco.mj_forward(m, self.reference)
        self.start_z = float(d.body('box').xpos[2])
        self.start_distance = max(self._alignment_error(), .001)
        self.best_distance, self.best_lift = self.start_distance, 0.
        self.touched_both = False
        self.anchor, self.hold_time = None, 0.
        self.jaw_target = .038
        self.steps, self.done = 0, False
        return self._observe(), {}

    def _alignment_error(self):
        box = self.data.geom(self.box)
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
        return .02*(action[4]+1)

    def _contacts(self):
        d = self.data
        loads = np.zeros(2)
        other_support, table_load, arm_box_load = False, 0., 0.
        wrench = np.zeros(6)
        for i, c in enumerate(d.contact):
            a, b = c.geom1, c.geom2
            mujoco.mj_contactForce(self.model, d, i, wrench)
            normal = max(0., wrench[0])
            if self.box in (a, b):
                other = b if a == self.box else a
                if other in self.pads:
                    loads[self.pads.index(other)] += normal
                else:
                    other_support = other_support or bool(normal > .01)
                    if other != self.table:
                        arm_box_load += normal
            if self.table in (a, b) and self.box not in (a, b):
                table_load += normal
        return bool(np.min(loads) > .05), other_support, float(max(max(loads), table_load, arm_box_load))

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset before stepping a new episode')
        a = np.asarray(action, dtype=float)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError('Expected five finite action values')
        jaw_goal = self._command(np.clip(a, -1., 1.))
        m, d = self.model, self.data
        h = m.opt.timestep
        peak, excess, lift = 0., 0., 0.
        success = False
        for _ in range(round(DT/h)):
            d.ctrl[self.arm] = self.reference.qpos[self.qa] + d.qfrc_bias[self.dofs]/self.kp
            self.jaw_target += np.clip(jaw_goal-self.jaw_target, -.08*h, .08*h)
            d.ctrl[self.jaws] = self.jaw_target
            mujoco.mj_step(m, d)
            grip, supported, load = self._contacts()
            self.touched_both |= grip
            peak = max(peak, load)
            excess += max(0., load-8.)*h
            box = d.body('box').xpos
            height = box[2]-self.start_z
            if grip and not supported:
                lift = max(lift, min(height, LIFT))
            if grip and not supported and height >= LIFT:
                relative = d.site_xmat[self.tip].reshape(3, 3).T @ (box-d.site_xpos[self.tip])
                if self.anchor is None or np.linalg.norm(relative-self.anchor) > .003:
                    self.anchor, self.hold_time = relative, 0.
                self.hold_time += h
            else:
                self.anchor, self.hold_time = None, 0.
            if self.hold_time >= HOLD:
                success = True
                break
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError('MuJoCo reported unstable dynamics')
        mujoco.mj_forward(m, d)
        self.steps += 1
        box = d.body('box').xpos
        lost = bool(box[2] < self.surface-.04 or not (.23 < box[0] < .54 and abs(box[1]) < .17))
        near, high = min(self.best_distance, self._alignment_error()), max(self.best_lift, lift)
        reward = ((self.best_distance-near)/self.start_distance + 2*(high-self.best_lift)/LIFT
                  - .3*DT - .12*excess + 10*success - 3*lost)
        self.best_distance, self.best_lift = near, high
        terminated = success or lost
        truncated = self.steps >= 200 and not terminated
        self.done = terminated or truncated
        info = dict(success=success, lost=lost, bilateral=grip, supported=supported,
                    touched_both=self.touched_both, best_alignment_m=near, best_lift_m=high,
                    height_m=float(box[2]-self.start_z), hold_s=self.hold_time, peak_load_n=peak)
        if self.done:
            info['initial_box_xy_yaw'] = self.initial_box_xy_yaw
        return self._observe(), float(reward), terminated, truncated, info
