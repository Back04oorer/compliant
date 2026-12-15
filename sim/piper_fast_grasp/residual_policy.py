"""Continuous, causal lateral admittance and learned residuals for the TopCam Student."""
import torch
from torch import nn

VERSION = 'nero-admittance-v1'
PERIOD = 4
WINDOW = 100
OUTPUTS = 5
INPUTS = 12+2+2+2+1+1+OUTPUTS


def network(outputs=OUTPUTS):
    return nn.Sequential(nn.Linear(INPUTS, 96), nn.Tanh(), nn.Linear(96, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


def integrate(displacement, speed, force, stiffness):
    """Semi-implicit 10 ms integration of a critically damped 1 kg virtual mass."""
    k = stiffness[:, None]
    speed = speed+.01*(force-k*displacement-2.*k.sqrt()*speed)
    return displacement+.01*speed, speed


class Response:
    """No externally supplied pulse time, true force, contact flags or reference trace."""
    def __init__(self, stiffness):
        self.k = stiffness
        self.force = stiffness.new_zeros((len(stiffness), 2))
        self.shift = torch.zeros_like(self.force)
        self.speed = torch.zeros_like(self.force)
        self.tail = torch.zeros_like(stiffness)
        self.mix = torch.zeros_like(stiffness)
        self.action = stiffness.new_zeros((len(stiffness), OUTPUTS))

    def observe(self, x, estimate):
        width = x[:, 7]*.02+.04
        z = x[:, 2]*.06+.02
        # Ignore contact loads after closing. Require persistent evidence of a push.
        estimate = estimate.clamp(-18., 18.)
        evidence = (estimate*self.force).sum(1) > 9.
        self.force = .4*self.force+.6*estimate
        loaded = (self.force.norm(dim=1) > 3.2) & evidence & (width > .050) & (z < .085)
        self.tail = torch.where(loaded, 23., (self.tail-1.).clamp_min(0.))
        self.mix = torch.minimum(self.mix+.5, (self.tail/6.).clamp_max(1.))
        self.shift, self.speed = integrate(self.shift, self.speed, self.force*loaded[:, None], self.k)
        return torch.cat((x, self.force/10., self.shift/.025, self.speed/.25,
                          self.mix[:, None], (self.k[:, None]-450.)/200., self.action), 1).clamp(-5., 5.)

    def correct(self, x, raw, tilt, sample):
        """Bounded continuous corrections, recomputed at 100 Hz even between PPO updates."""
        self.action = torch.where((self.mix > 0)[:, None], sample.tanh(), 0.)
        a = self.action
        z = x[:, 2]*.06+.02
        # Position servo around the estimated grasp center. Some yielding already
        # comes from the unchanged joint PD. PPO can adjust the remaining feedforward.
        offset = self.shift*(.42+.55*a[:, 4:5])
        xy = .72*(x[:, :2]*.03+offset) - .9*x[:, 3:5]*.0025 + .010*a[:, :2]
        dz = .72*(.056+.015*a[:, 2]-z)
        jaw = .54+.23*a[:, 3]
        correction = torch.cat((xy.clamp(-.024, .024), dz[:, None].clamp(-.014, .025),
                                torch.zeros_like(dz[:, None]), jaw[:, None]), 1)
        return torch.lerp(raw, correction, self.mix[:, None]), torch.lerp(tilt, torch.ones_like(tilt), self.mix)
