"""Pre-grasp PPO options around the frozen TopCam Student. Simulation only."""
import numpy as np
import torch
from torch import nn

from .mit_student import MitStudent, digest, ik, load, tip_kinematics

ENTRY = .085
PERIOD = 5  # control ticks per option
DECISIONS = 20
FEATURES = 24
MODES = ('student', 'yield', 'realign', 'center')
VERSION = 'topcam-approach-ppo-v1'


def network(outputs=len(MODES)):
    return nn.Sequential(nn.Linear(FEATURES, 96), nn.Tanh(), nn.Linear(96, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class OptionActor(nn.Sequential):
    """With the longer option, initialize a preference for realigning near 10 mm deviation."""
    def __init__(self, extended):
        super().__init__(*network())
        self.extended = extended

    def forward(self, x):
        logits = super().forward(x)
        if self.extended:
            logits[:, 0] += (4.*(1.-x[:, 12])).clamp(-4., 4.)
        return logits


class Window:
    """Shared option clock. Never observe applied force, contact labels, or the reference trace."""
    def __init__(self, like, extended):
        self.extended = extended
        self.period = 2 if extended else PERIOD
        self.mode = torch.zeros_like(like, dtype=torch.long)
        self.left = torch.zeros_like(self.mode)
        self.count = torch.zeros_like(self.mode)

    def decide(self, sample, z, width, valid):
        if not self.extended:
            active = (width > .050) & valid
            self.mode = torch.where(active, sample, 0)
            return active, self.mode
        active = (self.left == 0) & (self.count < 2) & (z > .028) & (z < .044) & (width > .052) & valid
        begin = active & (sample != 0)
        self.count += begin
        self.mode = torch.where(self.left > 0, self.mode, torch.where(active, sample, 0))
        self.left = torch.where(begin, 20, self.left)
        # Yield for 80 ms then align for 120 ms, or start the chosen correction immediately.
        motion = torch.where((self.mode == 1) & (self.left <= 12), 2, self.mode)
        self.left = (self.left-self.period).clamp_min(0)
        return active, motion


def features(x, last, previous_mode):
    """Only proprioception, the initial pose estimate and the previous option. No simulator forces."""
    error = x[:, :2]*3.
    v = x[:, 3:5]
    local = torch.stack((error.norm(dim=1), v.norm(dim=1), (error*v).sum(1),
                         (x[:, 2]-.5)*2., (x[:, 7]-.8)*2.), dim=1)
    history = torch.cat((last[:, :2]*3., last[:, 3:5], (previous_mode[:, None] == 1).float(),
                         (previous_mode[:, None] == 2).float(), (previous_mode[:, None] == 3).float()), 1)
    return torch.cat((x, local, history), 1).clamp(-5, 5)


def alternative(x, mode):
    """Keep the jaw open, with three different lateral/vertical responses in Cartesian space."""
    z = x[:, 2]*.06+.02
    err = x[:, :2]*.03
    retract = mode == 2
    yielding = mode == 1
    gain = torch.where(yielding, 0., torch.where(retract, .65, .9))
    xy = (gain[:, None]*err).clamp(-.022, .022)
    aim = torch.where(yielding, .052, torch.where(retract, .065, .037))
    dz = (.7*(aim-z)).clamp(-.014, .025)
    jaw = torch.where(mode == 3, .36, .60)
    return torch.cat((xy, dz[:, None], torch.zeros_like(dz[:, None]), jaw[:, None]), dim=1)


class RecoveryStudent(MitStudent):
    """The evaluation path uses the original NumPy IK and StudentTrial checks."""
    def __init__(self, base, policy, env):
        super().__init__(load(base), env)
        payload = torch.load(policy, map_location='cpu', weights_only=True)
        if payload['version'] != VERSION or payload['base'] != digest(base):
            raise ValueError('Incompatible recovery policy or base')
        self.extended = payload.get('extended', False)
        self.recovery = OptionActor(self.extended)
        self.recovery.load_state_dict(payload['actor'])
        if not all(torch.isfinite(p).all() for p in self.recovery.parameters()):
            raise ValueError('Nonfinite recovery weights')
        self.recovery.eval()
        self.options = []

    @torch.no_grad()
    def predict(self, state, pose, *, previous_opening=None):
        if self.progress is None:
            self.clock = -1
            self.window = Window(torch.zeros(1, device='cpu'), self.extended)
            self.options = []
            self.previous_x = torch.zeros(1, 12, device='cpu')
        self.observe(state, pose)
        z = self.pending.previous[2]-self.env.surface
        if self.clock < 0 and z < ENTRY:
            self.clock = 0
        option = 0
        if 0 <= self.clock < PERIOD*DECISIONS:
            x = torch.from_numpy(self.features)[None]
            if self.clock % self.window.period == 0:
                obs = features(x, self.previous_x, self.window.mode)
                sample = self.recovery(obs).argmax(1)
                _, mode = self.window.decide(sample, x.new_tensor([z]), x.new_tensor([state.width]),
                                             torch.ones(1, dtype=torch.bool, device='cpu'))
                self.options.append(int(mode))
                self.previous_x = x
            self.clock += 1
            option = self.options[-1]
        if not option:
            return super().predict(state, pose, previous_opening=previous_opening)
        action = alternative(x, torch.tensor([option], device='cpu'))[0].numpy().astype(float)
        env = self.env
        goal = ik(env, np.asarray(state.q), state.width, action)
        env.reference.qpos[env.qa] = goal
        tip_kinematics(env)
        tips = np.stack((self.pending.previous, env.reference.site_xpos[env.tip]))
        return action, np.r_[goal, .05*(1+action[4])], tips
