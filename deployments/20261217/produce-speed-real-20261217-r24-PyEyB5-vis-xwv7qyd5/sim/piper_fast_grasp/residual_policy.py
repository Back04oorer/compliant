"""Continuous, causal translational admittance and learned residuals for the TopCam Student."""
import torch
from torch import nn

VERSION = 'nero-admittance-v1'
XYZ_VERSION = 'nero-admittance-xyz-v1'
TRANSIT_VERSION = 'nero-admittance-transit-v1'
TOUCH_VERSION = 'nero-admittance-touch-v1'
WIDE_VERSION = 'nero-admittance-range-v1'
SUSTAIN_VERSION = 'nero-admittance-duration-v1'
MAX_PUSH_TICKS = 200  # 100 Hz, inclusive upper endpoint
SUSTAIN_WINDOW = 256  # training snapshots, 18 ticks to onset + 200 of load + 34 for recovery
TOUCH_K = (40., 85.)
TRANSIT_WINDOW = 230
PERIOD = 4
WINDOW = 100
OUTPUTS = 5
INPUTS = 12+2+2+2+1+1+OUTPUTS
Z_MIN, Z_MAX = .033, .078  # bounds on the open-jaw response target above the table


def duration_ticks(draw):
    """Uniform 10 ms bins, plus extra coverage for brief pushes and the 2 s endpoint."""
    # First 75% includes all 201 durations. Exact zero is a no-load trial.
    even = (draw*(MAX_PUSH_TICKS+1)/.75).long()
    short = ((draw-.75)*200.).long()+1
    return torch.where(draw < .75, even, torch.where(draw < .875, short, MAX_PUSH_TICKS))


def spatial_force(xy, mode, elevation):
    """Keep the sampled norm. Mix 25% horizontal, 25% vertical and 50% isotropic."""
    z = 2.*elevation-1.
    z = torch.where(mode < .25, 0., torch.where(mode < .5, torch.where(z < 0., -1., 1.), z))
    radial = (1.-z.square()).clamp_min(0.).sqrt()
    return torch.cat((xy*radial[:, None], (xy.norm(dim=1)*z)[:, None]), 1)


def network(outputs=OUTPUTS, axes=2, transit=False):
    inputs = INPUTS+3*(axes-2)+(4 if transit else 0)
    return nn.Sequential(nn.Linear(inputs, 96), nn.Tanh(), nn.Linear(96, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


def integrate(displacement, speed, force, stiffness):
    """Semi-implicit 10 ms integration of a critically damped 1 kg virtual mass."""
    k = stiffness[:, None]
    speed = speed+.01*(force-k*displacement-2.*k.sqrt()*speed)
    return displacement+.01*speed, speed


def touch_integrate(displacement, speed, force, stiffness):
    """Soft near zero load, saturating at 45 mm. Tune mass with K for a 28/s response."""
    offset = force/stiffness[:, None]
    offset = offset/torch.sqrt(1.+(offset/.045).square().sum(1, keepdim=True))
    omega2 = 28.**2
    return integrate(displacement, speed, offset*omega2, torch.full_like(stiffness, omega2))


def wide_integrate(displacement, speed, force, stiffness):
    """Increase compliance below 1 N without amplifying the largest pushes."""
    scale = 1.+.65/(1.+(force/.75).square().sum(1, keepdim=True))
    return touch_integrate(displacement, speed, force*scale, stiffness)


def weak_compensation(estimate):
    """Compensate the observed under-response below 0.5 N, preserving zero and direction."""
    return estimate*(1.+1.5/(1.+(estimate/.25).square().sum(-1, keepdim=True)))


class Response:
    """No externally supplied pulse time, true force, contact flags or reference trace."""
    def __init__(self, stiffness, axes=2):
        self.k = stiffness
        self.force = stiffness.new_zeros((len(stiffness), axes))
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
        xy = .72*(x[:, :2]*.03+offset[:, :2]) - .9*x[:, 3:5]*.0025 + .010*a[:, :2]
        height = .056+.015*a[:, 2]
        if offset.shape[1] == 3:
            height = (height+offset[:, 2]).clamp(Z_MIN, Z_MAX)
        dz = .72*(height-z)
        jaw = .54+.23*a[:, 3]
        correction = torch.cat((xy.clamp(-.024, .024), dz[:, None].clamp(-.014, .025),
                                torch.zeros_like(dz[:, None]), jaw[:, None]), 1)
        return torch.lerp(raw, correction, self.mix[:, None]), torch.lerp(tilt, torch.ones_like(tilt), self.mix)


class TransitResponse(Response):
    """Pause at the measured approach pose, yield, then rejoin the Student."""
    def __init__(self, stiffness, *, touch=False, responsive=False, wide=False):
        super().__init__(stiffness, 3)
        if responsive and not touch:
            raise ValueError('Velocity lead requires touch mode')
        if wide and not touch:
            raise ValueError('Full-range response requires the predictive observer')
        self.wide = wide
        self.responsive = responsive or wide
        self.dynamics = wide_integrate if wide else touch_integrate if touch else integrate
        self.previous = self.anchor = None
        self.touch = touch
        self.duration = 34. if touch else 29.

    def observe(self, x, estimate):
        # Express the wrist trajectory in coordinates relative to the grasp center.
        self.position = torch.cat((-.03*x[:, :2], .02+.06*x[:, 2:3]), 1)
        if self.previous is None:
            self.previous = self.anchor = self.position
        if self.wide:
            estimate = estimate*(22./estimate.norm(dim=1, keepdim=True).clamp_min(22.))
            evidence = (estimate*self.force).sum(1) > .015
            threshold = .16
        else:
            estimate = estimate.clamp(-18., 18.)
            evidence = (estimate*self.force).sum(1) > (.32 if self.touch else 10.)
            threshold = .65 if self.touch else 3.4
        self.force = .4*self.force+.6*estimate
        open_jaw = (.04+.02*x[:, 7] > .047) & (self.position[:, 2] > .021)
        if self.wide:
            # Do not initiate an intervention on contact while closing around the cube.
            open_jaw &= (self.position[:, 2] > .032) | (self.mix > 0)
        loaded = (self.force.norm(dim=1) > threshold) & evidence & open_jaw
        start = loaded & (self.tail == 0)
        # Two samples precede the persistent-load decision. Do not move this
        # reference with the arm during a push or use the simulator's onset.
        self.anchor = torch.where(start[:, None], self.previous, self.anchor)
        self.previous = self.position-.0025*x[:, 3:6]
        self.tail = torch.where(loaded, self.duration, (self.tail-1.).clamp_min(0.))
        fade = self.tail
        if self.responsive:
            # Return to the grasp policy earlier during the final approach.
            fade = (fade-10.*self.proximity()).clamp_min(0.)
        self.mix = torch.minimum(self.mix+.65, (fade/6.).clamp_max(1.))
        self.shift, self.speed = self.dynamics(self.shift, self.speed, self.force*loaded[:, None], self.k)
        stiffness = (self.k-60.)/25. if self.touch else (self.k-450.)/200.
        error = (self.anchor-self.position)*(self.tail > 0)[:, None]
        return torch.cat((x, self.force/10., self.shift/.025, self.speed/.25,
                          self.mix[:, None], stiffness[:, None], self.action,
                          error/.025, self.tail[:, None]/self.duration), 1).clamp(-5., 5.)

    def proximity(self):
        return ((.092-self.anchor[:, 2])/.03).clamp(0., 1.)

    def correct(self, x, raw, tilt, sample):
        self.action = torch.where((self.mix > 0)[:, None], sample.tanh(), 0.)
        a = self.action
        # During transit return locally. Only center over the cube near the table.
        near = self.proximity()
        center = near*((self.duration-self.tail)/13.).clamp(0., 1.)
        xy = self.anchor[:, :2]*(1.-center[:, None])
        z = torch.lerp(self.anchor[:, 2], self.anchor[:, 2].clamp(.052, .067), center)
        gain = (.98+.16*a[:, 4:5]) if self.touch else (.58+.28*a[:, 4:5])
        offset = self.shift
        floor, feedback = (.046 if self.touch else .036), .85
        if self.responsive:
            # Extrapolate the virtual spring, without using future measurements.
            # Limit the 3-D offset before residual corrections, especially near the cube.
            offset = self.shift+.075*self.speed
            offset = offset*(.045/offset.norm(dim=1, keepdim=True).clamp_min(.045))
            offset = offset*(1.-.63*near[:, None])
            floor, feedback = .056, 1.25
        if self.wide:
            # Some displacement already comes from the unchanged joint PD.
            # Keep room for that deflection at large loads, particularly over the block.
            load = self.force.norm(dim=1, keepdim=True)
            excess = (load-5.).clamp(0., 15.)
            offset = offset*(1.-.014*excess)
            floor = floor+.0007*excess*near[:, None]+.00065*(-self.force[:, 2:3]).relu()
        target = torch.cat((xy, z[:, None]), 1)+gain*offset+.006*a[:, :3]
        # Bound only the target, retaining the existing IK and contact checks.
        goal = torch.cat((target[:, :2], target[:, 2:3].clamp_min(floor).clamp_max(.195)), 1)
        delta = (feedback*(goal-self.position)-1.35*x[:, 3:6]*.0025).clamp(-.025, .025)
        jaw = .56+.16*a[:, 3:4]
        correction = torch.cat((delta, torch.zeros_like(jaw), jaw), 1)
        return torch.lerp(raw, correction, self.mix[:, None]), torch.lerp(tilt, torch.ones_like(tilt), self.mix)
