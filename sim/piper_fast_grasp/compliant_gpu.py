"""MuJoCo Warp sampling for the 100 Hz centered MIT Student, with unchanged fitted PD."""
import math

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .compliant_policy import alternative
from .gpu_env import classify
from .mit_fp_vision import FIT, plant
from .mit_student import digest, load, wide_workspace


@wp.kernel
def jaw_drive(ctrl: wp.array2d[float], target: wp.array[float], jaw: wp.array[float]):
    w = wp.tid()
    jaw[w] += wp.clamp(target[w]-jaw[w], -.00008, .00008)
    ctrl[w, 7] = jaw[w]
    ctrl[w, 8] = -jaw[w]


@wp.kernel
def collisions(ncon: wp.array[int], world: wp.array[int], geom: wp.array[wp.vec2i],
               frame: wp.array[wp.mat33], pos: wp.array[wp.vec3], dist: wp.array[float],
               xyz: wp.array2d[wp.vec3], state: wp.array2d[int]):
    i = wp.tid()
    if i >= ncon[0]:
        return
    w = world[i]
    a = geom[i][0]
    b = geom[i][1]
    if (a == 0 or b == 0) and a != 1 and b != 1:
        wp.atomic_max(state, w, 0, 1)
    if a == 1 or b == 1:
        other = a if b == 1 else b
        if (other == 12 or other == 13) and state[w, 3] == 0 and dist[i] <= 0.0:
            if pos[i][2] > xyz[w, 1][2]+.012 and wp.abs(frame[i][0, 2]) > .85:
                wp.atomic_max(state, w, 1, 1)


@wp.kernel
def contacts(loads: wp.array2d[float], xyz: wp.array2d[wp.vec3], state: wp.array2d[int],
             best: wp.array[float], z0: float, nefc: wp.array[int], ncon: wp.array[int],
             cap: int, jcap: int, overflow: wp.array[int]):
    w = wp.tid()
    if nefc[w] >= jcap or ncon[0] >= cap:
        wp.atomic_max(overflow, 0, 1)
    grip = loads[w, 0] > .05 and loads[w, 1] > .05
    state[w, 2] = state[w, 2]+1 if grip else 0
    if state[w, 2] >= 60:
        state[w, 3] = 1
    if grip and loads[w, 2] <= .01:
        best[w] = wp.max(best[w], xyz[w, 1][2]-z0)


def axes(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).view(-1, 3, 3)


def solve(q, jac, rot, delta, z, tilt, limits, eye):
    """Batched counterpart of mit_student.ik before the final FK clearance correction."""
    low, high = limits
    lo, hi = low+.006-q, high-.006-q
    hi[:, 5] = torch.minimum(hi[:, 5], .799+.50*(1.50-q[:, 6]).relu()-q[:, 5])
    up = delta[:, 2] > 0
    weight = torch.where(up, tilt, 1.)
    yaw = torch.where(up, .04, 1.)
    offset = torch.stack((-rot[:, 1, 2], rot[:, 0, 2]), 1)*.95
    rhs = torch.cat((delta[:, :3], offset*weight[:, None], delta[:, 3:4]*yaw[:, None]), 1)
    jac[:, 3:5] *= weight[:, None, None]
    jac[:, 5] *= yaw[:, None]
    damping = torch.where(up, .0008, .00035)[:, None, None]*eye
    free = torch.ones_like(q)
    dq = torch.zeros_like(q)
    active = torch.ones_like(up)
    for _ in range(7):
        part = jac*free[:, None, :]
        residual = rhs-(jac @ dq.unsqueeze(-1)).squeeze(-1)
        jt = part.transpose(1, 2)
        sol = torch.linalg.solve_ex(part @ jt+damping, residual.unsqueeze(-1)).result
        inc = (jt @ sol).squeeze(-1)
        dq = torch.where(active[:, None], dq+inc, dq)
        clipped = dq.clamp(lo, hi)
        excess, index = (dq-clipped).abs().max(1)
        active = active & up & (excess > 1.e-6)
        free.scatter_(1, index[:, None], 0.)
        dq = torch.where(active[:, None], clipped*(1-free), clipped)

    special = (z < .029) & (delta[:, 2] < 0)
    final = torch.zeros_like(q)
    j = jac[:, :2, 0]
    final[:, 0] = (j*rhs[:, :2]).sum(1)/j.square().sum(1)
    final[:, 1] = torch.maximum(.01968-z, rhs[:, 2])/jac[:, 2, 1]
    wrist = rhs[:, 3:]-(jac[:, 3:, :4] @ final[:, :4, None]).squeeze(-1)
    final[:, 4:] = torch.linalg.solve_ex(jac[:, 3:, 4:], wrist[:, :, None]).result.squeeze(-1)
    return torch.where(special[:, None], final.clamp(lo, hi), dq), lo, hi


class Worlds:
    def __init__(self, count, base, bank):
        self.n = count
        wp.set_device('cuda:0')
        self.stream = wp.Stream('cuda:0')
        wp.set_stream(self.stream)
        torch.cuda.set_stream(wp.stream_to_torch(self.stream))
        self.actor = load(base).requires_grad_(False).cuda()
        with np.load(bank) as data:
            if str(data['base']) != digest(base) or str(data['fit']) != digest(FIT):
                raise ValueError('Bank and Student dynamics do not match')
            self.bank = {k: torch.as_tensor(data[k], device='cuda', dtype=torch.float32)
                         for k in data.files if data[k].ndim}
        e = plant()
        e.delayed_gripper()
        wide_workspace(e, centered=True)
        e.reset(seed=0)
        if (e.pads, e.box, e.table, e.pad_sites, e.tip, e.box_body) != ([12, 13], 1, 0, [1, 2], 0, 1):
            raise ValueError('Unexpected contact indices')
        self.body = e.model.body('gripper_base').id
        self.surface, self.z0 = e.surface, e.start_z
        self.limits = torch.as_tensor(e.limits, device='cuda', dtype=torch.float32)
        self.center = torch.as_tensor(e.policy_center, device='cuda', dtype=torch.float32)
        self.eye = torch.eye(6, device='cuda')
        self.m = mjw.put_model(e.model)
        d = self.d = mjw.put_data(e.model, e.data, nworld=count, nconmax=24, nccdmax=24, njmax=192)
        self.ref = mjw.put_data(e.model, e.reference, nworld=count, nconmax=4, njmax=48)
        self.q, self.v, self.warm, self.ctrl, self.wrench = map(wp.to_torch, (
            d.qpos, d.qvel, d.qacc_warmstart, d.ctrl, d.xfrc_applied))
        self.tip = wp.to_torch(d.site_xpos)[:, 0]
        self.rotation = wp.to_torch(d.site_xquat)[:, 0]
        self.goal = wp.zeros(count, dtype=float)
        self.jaw = wp.zeros(count, dtype=float)
        self.state = wp.zeros((count, 4), dtype=int)
        self.s = wp.to_torch(self.state)
        self.best = wp.zeros(count, dtype=float)
        self.height = wp.to_torch(self.best)
        self.overflow = wp.zeros(1, dtype=int)
        self.loads = wp.zeros((count, 3), dtype=float)
        self.ids = wp.array(range(d.naconmax), dtype=int)
        self.forces = wp.empty(d.naconmax, dtype=wp.spatial_vector)
        self.substep()
        mjw.kinematics(self.m, self.ref)
        with wp.ScopedCapture() as sub:
            self.substep()
        self.physics = sub.graph
        with wp.ScopedCapture() as fk:
            mjw.kinematics(self.m, self.d)
        self.fk = fk.graph
        with wp.ScopedCapture() as k:
            mjw.kinematics(self.m, self.ref)
        self.check_fk = k.graph

    def enable_prediction(self, *, vary_inertia=False):
        """Independent 10 ms prediction with no block or applied wrench near the arm."""
        e = plant()
        e.delayed_gripper()
        e.reset(seed=0)
        if not e.gravity_compensated or abs(e.model.opt.timestep-.001) > 1e-8:
            raise ValueError('Expected the 1 kHz gravity-compensated MIT plant')
        # Perturb only the estimator's model. Never modify the controlled arm.
        free_model = self.m
        if vary_inertia:
            free_model = self.prediction_model = mjw.put_model(e.model)
            self.nominal_inertia = wp.to_torch(free_model.dof_armature).clone()
            self.predicted_inertia = self.nominal_inertia.repeat(self.n, 1)
            free_model.dof_armature = wp.from_torch(self.predicted_inertia)
        free = self.free = mjw.put_data(e.model, e.data, nworld=self.n, nconmax=8, njmax=96)
        self.free_q, self.free_v, self.free_warm, self.free_ctrl = map(
            wp.to_torch, (free.qpos, free.qvel, free.qacc_warmstart, free.ctrl))
        self.free_q[:, :3] = self.free_q.new_tensor([2., 2., 1.])
        self.free_q[:, 3:7] = self.free_q.new_tensor([1., 0., 0., 0.])
        mjw.step(free_model, free)
        with wp.ScopedCapture() as sub:
            mjw.step(free_model, free)
        self.prediction = sub.graph

    def vary_prediction(self, validation):
        self.predicted_inertia.copy_(self.nominal_inertia)
        if not validation:
            # Keep half the worlds matched and vary the common armature scale in the rest.
            n = self.n//2
            scale = torch.empty((n, 1), device='cuda').uniform_(.94, 1.06)
            self.predicted_inertia[:n, 6:13] *= scale

    def unloaded_velocity(self, q, v, width, target):
        # Use the same inputs as the CPU observer, including the measured opening.
        self.free_q[:, 2] = 1.
        self.free_q[:, 7:14] = q
        self.free_q[:, 14] = .5*width
        self.free_q[:, 15] = -.5*width
        self.free_v.zero_()
        self.free_v[:, 6:13] = v
        self.free_warm.zero_()
        self.free_ctrl[:, :7] = target
        self.free_ctrl[:, 7:9] = self.free_q[:, 14:16]
        for _ in range(10):
            wp.capture_launch(self.prediction)
        return self.free_v[:, 6:13]

    def substep(self):
        d, c = self.d, self.d.contact
        wp.launch(jaw_drive, self.n, inputs=[d.ctrl, self.goal, self.jaw])
        mjw.step(self.m, d)
        self.loads.zero_()
        mjw.contact_force(self.m, d, self.ids, False, self.forces)
        wp.launch(classify, d.naconmax, inputs=[d.nacon, c.worldid, c.geom, c.frame, c.pos,
                                                self.forces, d.site_xpos, d.site_xquat, self.loads])
        wp.launch(collisions, d.naconmax, inputs=[d.nacon, c.worldid, c.geom, c.frame, c.pos, c.dist,
                                                  d.xpos, self.state])
        wp.launch(contacts, self.n, inputs=[self.loads, d.xpos, self.state, self.best, self.z0,
                                           d.nefc, d.nacon, d.naconmax, d.njmax, self.overflow])

    def reset(self, indices):
        b = {k: v[indices] for k, v in self.bank.items()}
        self.q.copy_(b['q'])
        self.reference_xy0 = self.q[:, :2].clone()
        self.v.copy_(b['v'])
        self.warm.copy_(b['warm'])
        wp.to_torch(self.jaw).copy_(b['jaw'])
        self.command, self.queue = b['command'], b['queue']
        self.xy, self.yaw = b['xy'], b['yaw']
        self.previous, self.minimum = b['previous'], b['minimum']
        self.reference, self.length = b['reference'], b['length']
        self.s.zero_()
        self.height.zero_()
        self.wrench.zero_()
        self.invalid = torch.zeros(self.n, dtype=torch.bool, device='cuda')
        wp.capture_launch(self.fk)

    def observe(self):
        self.z = self.tip[:, 2]-self.surface
        self.minimum = torch.minimum(self.minimum, self.z)
        self.width = (self.q[:, 14]-self.q[:, 15]).clamp(0., .1)
        self.rot = axes(self.rotation)
        yaw = self.yaw-torch.atan2(-self.rot[:, 1, 0], -self.rot[:, 0, 0])
        yaw = (yaw+math.pi/4) % (math.pi/2)-math.pi/4
        return torch.cat(((self.xy-self.tip[:, :2])/.03, (self.z[:, None]-.02)/.06,
                          (self.tip-self.previous)/.0025, yaw[:, None]/.3, (self.width[:, None]-.04)/.02,
                          (self.minimum[:, None]-.02)/.025, self.q[:, 12:13], (self.xy-self.center)/.05), 1)

    def prior(self, x):
        action = self.actor(x)
        t = ((self.z-self.minimum-.035)/.1).clamp(0., 1.)
        blend = t*t*(3.-2.*t)
        u, v = self.xy.unbind(1)
        goal = torch.stack((u+(-.385-u).clamp(-.038, .016), v, .254+.08*(-.36-u)), 1)
        action[:, :3] += blend[:, None]*(.9*(goal-self.tip)-2.2*(self.tip-self.previous)-action[:, :3])
        return action, 1.-.9*blend

    def target(self, action, tilt):
        axis = wp.to_torch(self.d.xaxis)[:, 1:8]
        arm = self.tip[:, None]-wp.to_torch(self.d.xanchor)[:, 1:8]
        jac = torch.cat((torch.cross(axis, arm, dim=-1), axis), -1).transpose(1, 2)
        q = self.q[:, 7:14]
        diff, lo, hi = solve(q, jac, self.rot, action, self.z, tilt, self.limits, self.eye)
        refq = wp.to_torch(self.ref.qpos)
        refq.copy_(self.q)
        for _ in range(3):
            refq[:, 7:14] = q+diff
            wp.capture_launch(self.check_fk)
            r = axes(wp.to_torch(self.ref.site_xquat)[:, 0])
            low = (wp.to_torch(self.ref.site_xpos)[:, 0, 2]-self.surface-.0101*r[:, 2, 0].abs()
                   -(self.width/2+.0071)*r[:, 2, 1].abs())
            adjust = (self.z < .080) & (low <= .0196)
            diff[:, 1] += torch.where(adjust, (.01975-low)/jac[:, 2, 1], 0.)
            diff.clamp_(lo, hi)
        return q+diff

    def step(self, x, mode, force):
        raw, tilt = self.prior(x)
        action = torch.where(mode[:, None] == 0, raw, alternative(x, mode))
        tilt = torch.where(mode == 0, tilt, 1.)
        self.advance(action, tilt, force)

    def advance(self, action, tilt, force):
        """Run one 100 Hz target through the fitted MIT plant and delayed jaw."""
        self.invalid |= (action[:, 2] > 0) & (self.width < .035)
        self.ctrl[:, :7] = self.target(action, tilt)
        desired = .05*(1.+action[:, 4].clamp(-1, 1))
        floor = torch.minimum(self.width-.006, (self.width-.016).clamp_min(.034))
        delta = (desired-self.command).clamp(-.0016, .0016)
        self.command += delta.clamp((floor-self.command).clamp_max(0.),
                                    (self.width+.006-self.command).clamp_min(0.))
        wp.to_torch(self.goal).copy_(.5*self.queue[:, 0])
        self.queue = torch.stack((self.queue[:, 1], self.command), 1)
        # MuJoCo xfrc_applied is world force at the body COM followed by torque.
        if force.shape not in ((self.n, 2), (self.n, 3)):
            raise ValueError('Expected one XY or XYZ wrist force per world')
        wrist = self.wrench[:, self.body]
        wrist.zero_()
        wrist[:, :force.shape[1]] = force
        self.previous = self.tip.clone()
        for _ in range(10):
            wp.capture_launch(self.physics)
        wp.capture_launch(self.fk)
        self.invalid |= ((self.s[:, :2] > 0).any(1) | (self.q[:, 2] > self.z0+.245)
                         | ((self.q[:, :2]-self.reference_xy0).norm(dim=1) > .045))
