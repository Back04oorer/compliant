"""Evaluate the continuous residual on the original 100 Hz Student and NumPy IK."""
import numpy as np
import torch

from .compliant_policy import ENTRY
from .mit_student import MitStudent, digest, ik, lift_feedback, load, tip_kinematics
from .residual_observer import measurements, observer
from .residual_policy import OUTPUTS, PERIOD, VERSION, WINDOW, Response, network


class ResidualStudent(MitStudent):
    def __init__(self, base, policy, env, stiffness=400.):
        super().__init__(load(base), env)
        if not self.actor.lift_feedback or not 300. <= stiffness <= 650.:
            raise ValueError('Requires the centered lift feedback Student and 300–650 N/m')
        payload = torch.load(policy, map_location='cpu', weights_only=True)
        if payload['base'] != digest(base):
            raise ValueError('Incompatible base Student')
        self.stiffness = stiffness
        self.estimator = observer().cpu().eval()
        self.residual = None
        if payload.get('version') == VERSION:
            self.residual = network().cpu().eval()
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

    @torch.no_grad()
    def predict(self, state, pose, *, previous_opening=None):
        if self.progress is None:
            self.clock = -1
            self.options, self.estimates = [], []
            self.response = Response(torch.tensor([self.stiffness], device='cpu', dtype=torch.float32))
            self.sample = self.response.action.new_zeros((1, OUTPUTS))
        self.observe(state, pose)
        tip = self.pending.previous
        if self.clock < 0 and tip[2]-self.env.surface < ENTRY:
            self.clock = 0
        if not 0 <= self.clock < WINDOW:
            return super().predict(state, pose, previous_opening=previous_opening)
        x = torch.from_numpy(self.features)[None]
        q, v = (torch.as_tensor(np.asarray(a), dtype=torch.float32, device='cpu').reshape(1, 7).clone()
                for a in (state.q, state.qd))
        stamp = state.stamp
        if not np.isfinite(stamp) or not torch.isfinite(v).all():
            raise ValueError('外力估计需要有效的速度与反馈时间戳')
        if self.clock and abs(stamp-self.last_stamp-.01) < .001:
            estimate = 10.*self.estimator(measurements(*self.last, v))
        else:
            estimate = x.new_zeros((1, 2))
        obs = self.response.observe(x, estimate)
        self.estimates.append(estimate[0].tolist())
        if self.clock % PERIOD == 0 and self.residual is not None:
            self.sample = self.residual(obs)
        active = bool(self.response.mix[0] > 0)
        self.options.append(int(active))
        self.clock += 1
        if not active:
            self.response.action.zero_()
            result = super().predict(state, pose, previous_opening=previous_opening)
        else:
            # Active only with an open jaw near the table. The base's lift blend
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
            self.env.reference.qpos[self.env.qa] = goal
            tip_kinematics(self.env)
            tips = np.stack((tip, self.env.reference.site_xpos[self.env.tip]))
            result = action, np.r_[goal, .05*(1.+action[4])], tips
        self.last_stamp = stamp
        self.last = q, v, x.new_tensor(result[1][:7])[None]
        return result
