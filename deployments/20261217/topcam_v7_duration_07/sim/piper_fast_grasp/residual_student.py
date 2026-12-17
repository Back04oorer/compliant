"""Evaluate the continuous residual on the original 100 Hz Student and NumPy IK."""
from dataclasses import replace

import mujoco
import numpy as np
import torch

from .compliant_policy import ENTRY
from .mit_student import MitStudent, digest, ik, lift_feedback, load, tip_kinematics
from .residual_observer import measurements, observer
from .residual_policy import (OUTPUTS, PERIOD, SUSTAIN_VERSION, TOUCH_K, TOUCH_VERSION, TRANSIT_VERSION,
                              TRANSIT_WINDOW, VERSION, WINDOW,
                              WIDE_VERSION, XYZ_VERSION, Response, TransitResponse, network, weak_compensation)


def wide_model(payload):
    return payload.get('version') in (WIDE_VERSION, SUSTAIN_VERSION) or (
        'version' not in payload and payload.get('wide', False))


def touch_model(payload):
    return payload.get('version') == TOUCH_VERSION or ('version' not in payload and payload.get('touch', False))


def default_stiffness(payload):
    if wide_model(payload):
        return 40.
    return 60. if touch_model(payload) else 400.


class FreeMotion:
    """Predict joint velocity from feedback and the previous command alone."""
    def __init__(self, env):
        if not env.gravity_compensated or abs(env.model.opt.timestep-.001) > 1e-8:
            raise ValueError('Expected the 1 kHz gravity-compensated MIT plant')
        self.model = env.model
        self.data = mujoco.MjData(self.model)
        self.qa, self.dofs, self.arm = env.qa, env.dofs, env.arm
        self.fingers, self.jaws = env.fingers, env.jaws

    def velocity(self, q, v, target, width, *, wrist_force=None):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.joint('box_free').qpos[:3] = [2., 2., 1.]
        d.qpos[self.qa], d.qvel[self.dofs] = q, v
        d.ctrl[self.arm] = target
        d.qpos[self.fingers] = d.ctrl[self.jaws] = [.5*width, -.5*width]
        if wrist_force is not None:
            # Hypothesis in the separate prediction data, never the plant's load.
            d.xfrc_applied[self.model.body('gripper_base').id, :3] = wrist_force
        mujoco.mj_step(self.model, d, nstep=10)
        return d.qvel[self.dofs]

    def consistent(self, history, estimate, measured, unloaded):
        """Can the estimated wrist force explain the joint velocity change?"""
        loaded = self.velocity(*history, wrist_force=estimate)
        return np.linalg.norm(measured-loaded) <= .35*np.linalg.norm(measured-unloaded)


class QuietStart:
    """Use extra sub-newton sensitivity only after a stable prediction interval."""
    def __init__(self):
        self.quiet = self.remaining = 0

    def apply(self, estimate, valid, active):
        if not valid:
            self.quiet = self.remaining = 0
            return estimate
        self.quiet = self.quiet+1 if float(estimate.norm()) < .015 else 0
        if self.quiet >= 3:
            self.remaining = 4
        elif not active:
            self.remaining = max(0, self.remaining-1)
        return weak_compensation(estimate) if self.remaining else estimate


class ResidualStudent(MitStudent):
    def __init__(self, base, policy, env, stiffness=None, *, responsive=False, fine=False, wrist_check=False,
                 wrist_reserve=False):
        super().__init__(load(base), env)
        payload = torch.load(policy, map_location='cpu', weights_only=True)
        if payload['base'] != digest(base):
            raise ValueError('Incompatible base Student')
        self.wide = wide_model(payload)
        if fine and not self.wide:
            raise ValueError('Weak-load compensation requires a range checkpoint')
        self.fine = fine
        if wrist_check and not self.wide:
            raise ValueError('Wrist consistency check requires a range checkpoint')
        self.wrist_check = wrist_check
        self.touch = self.wide or touch_model(payload)
        if responsive and not self.touch:
            raise ValueError('The responsive profile needs a touch checkpoint')
        self.responsive = responsive or self.wide
        self.stiffness = default_stiffness(payload) if stiffness is None else stiffness
        low, high = TOUCH_K if self.touch else (300., 650.)
        if not self.actor.lift_feedback or not low <= self.stiffness <= high:
            raise ValueError(f'Requires the centered lift feedback Student and {low:g}–{high:g} N/m')
        version = payload.get('version')
        self.sustain = version == SUSTAIN_VERSION
        if wrist_reserve and not self.sustain:
            raise ValueError('Wrist reserve requires a duration checkpoint')
        self.wrist_reserve = wrist_reserve
        self.transit = version in (TRANSIT_VERSION, TOUCH_VERSION, WIDE_VERSION, SUSTAIN_VERSION) or (
            version is None and payload.get('transit', False))
        self.axes = (3 if version in (XYZ_VERSION, TRANSIT_VERSION, TOUCH_VERSION, WIDE_VERSION, SUSTAIN_VERSION)
                     else payload.get('axes', 2))
        if self.touch and (self.axes != 3 or not self.transit):
            raise ValueError('Touch requires a three-axis transit model')
        self.free = FreeMotion(env) if self.touch else None
        if self.axes not in (2, 3) or (version == VERSION and self.axes != 2):
            raise ValueError('Unexpected wrist force dimensions')
        self.estimator = observer(self.axes, wide=self.wide).cpu().eval()
        self.residual = None
        if version in (VERSION, XYZ_VERSION, TRANSIT_VERSION, TOUCH_VERSION, WIDE_VERSION, SUSTAIN_VERSION):
            self.residual = network(axes=self.axes, transit=self.transit).cpu().eval()
            self.residual.load_state_dict(payload['actor'])
            self.estimator.load_state_dict(payload['observer'])
        elif 'model' in payload and 'rmse_n' in payload:
            # Observer-only control uses identical admittance and zero neural correction.
            self.estimator.load_state_dict(payload['model'])
        else:
            raise ValueError('Unknown recovery policy')
        for model in (self.estimator, self.residual):
            if model is not None and not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Nonfinite policy weights')

    def observe(self, state, pose):
        features = super().observe(state, pose)
        if (self.wide and self.progress is not None and self.response.mix[0] > 0
                and state.width > .047):
            # A downward displacement imposed during approach is not a grasp.
            # Rejoining the approach must not trigger the Student's lift blend.
            height = self.pending.previous[2]-self.env.surface
            minimum = min(height, float(self.response.anchor[0, 2]))
            self.pending = replace(self.pending, min_height=minimum)
            features[8] = (minimum-.02)/.025
        return features

    @torch.no_grad()
    def predict(self, state, pose, *, previous_opening=None):
        if self.progress is None:
            self.clock = -1
            self.sensitivity = QuietStart()
            self.options, self.estimates = [], []
            k = torch.tensor([self.stiffness], device='cpu', dtype=torch.float32)
            if self.transit:
                self.response = TransitResponse(k, touch=self.touch, responsive=self.responsive, wide=self.wide)
            else:
                self.response = Response(k, self.axes)
            self.sample = self.response.action.new_zeros((1, OUTPUTS))
        self.observe(state, pose)
        tip = self.pending.previous
        if self.clock < 0 and (self.transit or tip[2]-self.env.surface < ENTRY):
            self.clock = 0
        # The window limits new interventions. Finish a long push and its recovery
        # using feedback only, even when they cross the approach window boundary.
        continuing = self.sustain and self.response.mix[0] > 0
        self.in_window = bool(continuing or 0 <= self.clock < (TRANSIT_WINDOW if self.transit else WINDOW))
        if not self.in_window:
            return super().predict(state, pose, previous_opening=previous_opening)
        x = torch.from_numpy(self.features)[None]
        q, v = (torch.as_tensor(np.asarray(a), dtype=torch.float32, device='cpu').reshape(1, 7).clone()
                for a in (state.q, state.qd))
        stamp = state.stamp
        if not np.isfinite(stamp) or not torch.isfinite(v).all():
            raise ValueError('外力估计需要有效的速度与反馈时间戳')
        valid = self.clock > 0 and abs(stamp-self.last_stamp-.01) < .001
        if valid:
            predicted = None
            if self.free is not None:
                history = (*(a[0].numpy() for a in self.last), self.last_width)
                free_v = self.free.velocity(*history)
                predicted = v.new_tensor(free_v)[None]
            estimate = 10.*self.estimator(measurements(*self.last, v, predicted))
        else:
            estimate = x.new_zeros((1, self.axes))
        self.estimates.append(estimate[0].tolist())
        # Screen possible finger contacts only on approach, before an intervention.
        # Test the raw estimate before compensating for low-force under-response.
        if (self.wrist_check and valid and self.response.mix[0] == 0 and state.width > .047
                and .032 < tip[2]-self.env.surface < .060 and estimate.norm() > .08
                and not self.free.consistent(history, estimate[0].numpy(), state.qd, free_v)):
            estimate = torch.zeros_like(estimate)
            self.sensitivity = QuietStart()
        if self.fine:
            estimate = self.sensitivity.apply(estimate, valid, bool(self.response.mix[0] > 0))
        obs = self.response.observe(x, estimate)
        if self.clock % PERIOD == 0 and self.residual is not None:
            self.sample = self.residual(obs)
        active = bool(self.response.mix[0] > 0)
        self.options.append(int(active))
        self.clock += 1
        if not active:
            self.response.action.zero_()
            result = super().predict(state, pose, previous_opening=previous_opening)
        else:
            # Active only with an open jaw during approach. The base's lift blend
            # is computed on the same feedback before mixing in the correction.
            motion = self.actor(x)[0].numpy().astype(float)
            tilt = lift_feedback(motion, self.pending, self.progress, self.env.surface, self.period)
            act, weight = self.response.correct(x, x.new_tensor(motion)[None], x.new_tensor([tilt]), self.sample)
            action = act[0].numpy().astype(float)
            if not np.isfinite(action).all():
                raise ValueError('柔顺恢复动作无效')
            if action[2] > 0 and state.width < .035:
                raise ValueError('夹爪已接近空夹目标，停止抬升')
            action[4] = np.clip(action[4], -1., 1.)
            goal = ik(self.env, np.asarray(state.q), state.width, action, tilt_weight=float(weight[0]))
            if self.wrist_reserve:
                # Long lateral loads can wind joint 6 to its stop. Constrain the
                # target only, easing back by at most .02 rad if already close.
                lo, hi = self.env.limits[:, 5]
                goal[5] = np.clip(goal[5], min(lo+.18, state.q[5]+.02), max(hi-.18, state.q[5]-.02))
            self.env.reference.qpos[self.env.qa] = goal
            tip_kinematics(self.env)
            tips = np.stack((tip, self.env.reference.site_xpos[self.env.tip]))
            result = action, np.r_[goal, .05*(1.+action[4])], tips
        self.last_stamp = stamp
        self.last_width = state.width
        self.last = q, v, x.new_tensor(result[1][:7])[None]
        return result
