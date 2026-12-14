"""Batched NERO Lift20 mechanics in MuJoCo Warp 4.1 on CUDA."""
import mujoco_warp as mjw
from mujoco_warp._src.math import quat_to_mat
import torch
import warp as wp

from .env import HOME, VerticalLift20Env
from .model import SCENE

# Per-world integer state, indexed in milliseconds.
TICK, STREAK, GRASP, LIFTOFF, HOLD, WON, TOUCHED, SUPPORT = range(8)


@wp.kernel
def drive(ctrl: wp.array2d[float], bias: wp.array2d[float], ref: wp.array2d[float],
          kp: wp.array[float], goal: wp.array[float], jaw: wp.array[float]):
    w = wp.tid()
    for j in range(7):
        ctrl[w,j] = ref[w,7+j] + bias[w,6+j]/kp[j]
    jaw[w] += wp.clamp(goal[w]-jaw[w], -.00008, .00008)
    ctrl[w,7] = jaw[w]
    ctrl[w,8] = -jaw[w]


@wp.kernel
def classify(ncon: wp.array[int], world: wp.array[int], geom: wp.array[wp.vec2i],
             frame: wp.array[wp.mat33], pos: wp.array[wp.vec3], force: wp.array[wp.spatial_vector],
             site: wp.array2d[wp.vec3], quat: wp.array2d[wp.quat], loads: wp.array2d[float]):
    i = wp.tid()
    if i >= ncon[0]:
        return
    g = geom[i]
    if g[0] != 1 and g[1] != 1:
        return
    w = world[i]
    n = force[i][0]
    if n <= 0.:
        return
    other = g[0] if g[1] == 1 else g[1]
    if other == 12 or other == 13:
        f = other - 12
        rot = quat_to_mat(quat[w,1+f])
        normal = frame[i][0] @ rot
        sign = 1. if other == g[0] else -1.
        local = (pos[i] - site[w,1+f]) @ rot
        y = local[1] - .009
        width = wp.min(.010-.3073*y,.01169-.2257*(y+.0055))
        if sign*normal[2] <= -.8660254 and wp.abs(local[2]) <= .0015 and y >= -.01152 and y <= .0015 and wp.abs(local[0]) <= width+.0015:
            wp.atomic_add(loads,w,f,n)
            return
    if n > .01:
        wp.atomic_max(loads,w,2,n)


@wp.kernel
def track(loads: wp.array2d[float], geom: wp.array2d[wp.vec3], bodyq: wp.array2d[wp.quat],
          site: wp.array2d[wp.vec3], siteq: wp.array2d[wp.quat], z0: wp.array[float],
          state: wp.array2d[int], xy: wp.array[wp.vec2], relative: wp.array[wp.vec3],
          best: wp.array[float], nefc: wp.array[int], ncon: wp.array[int],
          cap: int, jcap: int, overflow: wp.array[int], core: wp.vec3, radius: float, surface: float):
    w = wp.tid()
    if nefc[w] >= jcap or ncon[0] >= cap:
        wp.atomic_max(overflow,0,1)
    if state[w,WON] != 0:
        return
    t = state[w,TICK]+1
    state[w,TICK] = t
    grip = loads[w,0] > .05 and loads[w,1] > .05
    supported = loads[w,2] > .01
    state[w,SUPPORT] = int(supported)
    streak = state[w,STREAK]+1 if grip else 0
    state[w,STREAK] = streak
    box = geom[w,1]
    if grip:
        state[w,TOUCHED] = 1
    if streak >= 60 and state[w,GRASP] == 0:
        state[w,GRASP] = t
        xy[w] = wp.vec2(box[0],box[1])
    h = box[2]-z0[w]
    if grip and not supported:
        best[w] = wp.max(best[w],wp.min(.2,h))
        extent = quat_to_mat(bodyq[w,1])[2]
        bottom = box[2] - wp.dot(wp.vec3(wp.abs(extent[0]),wp.abs(extent[1]),wp.abs(extent[2])),core) - radius - surface
        if streak >= 60 and bottom >= .01 and state[w,LIFTOFF] == 0:
            state[w,LIFTOFF] = t
        if h >= .2:
            offset = (box-site[w,0]) @ quat_to_mat(siteq[w,0])
            if state[w,HOLD] == 0 or wp.length(offset-relative[w]) > .003:
                relative[w] = offset
                state[w,HOLD] = 0
            state[w,HOLD] += 1
            if state[w,HOLD] >= 250:
                state[w,WON] = 1
            return
    state[w,HOLD] = 0


def rotate(q,v):
    u = q[...,1:]
    cross = torch.cross(u,v,dim=-1)
    return v + 2*(q[...,:1]*cross + torch.cross(u,cross,dim=-1))


def damped_joint_increment(reference, delta, damping):
    """Solve the NERO arm's damped differential IK at its reference pose."""
    tip = wp.to_torch(reference.site_xpos)[:,0]
    axis = wp.to_torch(reference.xaxis)[:,1:8]
    arm = tip[:,None]-wp.to_torch(reference.xanchor)[:,1:8]
    jac = torch.cat((torch.cross(axis,arm,dim=-1),axis),dim=-1).transpose(1,2)
    jt = jac.transpose(1, 2)
    solution = torch.linalg.solve_ex(jac @ jt + damping, delta.unsqueeze(2)).result
    return (jt @ solution).squeeze(2)


class GpuLift:
    def __init__(self,n,layout_scale=1.,scene=SCENE,tracker=None):
        self.layout_scale = layout_scale
        self.n = n
        wp.set_device('cuda:0')
        torch.cuda.synchronize()
        self.stream = wp.Stream('cuda:0')
        wp.set_stream(self.stream)
        torch.cuda.set_stream(wp.stream_to_torch(self.stream))
        host = VerticalLift20Env(scene=scene)
        self.layout_center = host.layout_center.tolist()
        self.xy_min = torch.as_tensor(host.xy_min, dtype=torch.float32, device='cuda')
        self.xy_max = torch.as_tensor(host.xy_max, dtype=torch.float32, device='cuda')
        self.surface = host.surface
        self.corner_radius = host.corner_radius
        self.core = wp.vec3(*(host.box_half_extents - host.corner_radius))
        assert host.box_body == 1
        host.reset(seed=11)
        hm = host.model
        assert (host.pads,host.box,host.table,host.pad_sites,host.tip) == ([12,13],1,0,[1,2],0)
        assert list(host.qa)==list(range(7,14)) and list(host.dofs)==list(range(6,13))
        self.m = mjw.put_model(hm)
        self.d = mjw.put_data(hm,host.data,nworld=n,nconmax=32,nccdmax=32,njmax=192)
        self.ref = mjw.put_data(hm,host.reference,nworld=n,nconmax=4,njmax=32)
        self.state = wp.zeros((n,8),dtype=int)
        self.anchor = wp.zeros(n,dtype=wp.vec2)
        self.relative = wp.zeros(n,dtype=wp.vec3)
        self.best = wp.zeros(n,dtype=float)
        self.goal = wp.zeros(n,dtype=float)
        self.jaw = wp.full(n,.038,dtype=float)
        self.z0 = wp.full(n,host.start_z,dtype=float)
        self.loads = wp.zeros((n,3),dtype=float)
        self.ids = wp.array(range(self.d.naconmax),dtype=int)
        self.force = wp.empty(self.d.naconmax,dtype=wp.spatial_vector)
        self.kp = wp.array(host.kp.tolist(),dtype=float)
        self.overflow = wp.zeros(1,dtype=int)
        self.home = torch.tensor(host.data.qpos,device='cuda',dtype=torch.float32)
        self.home_vel = torch.tensor(host.data.qvel,device='cuda',dtype=torch.float32)
        self.home_bias = torch.tensor(host.data.qfrc_bias,device='cuda',dtype=torch.float32)
        self.home_warmstart = torch.tensor(host.data.qacc_warmstart,device='cuda',dtype=torch.float32)
        self.home_force = torch.tensor(host.data.actuator_force[7:],device='cuda',dtype=torch.float32)
        self.limits = torch.tensor(host.limits,device='cuda',dtype=torch.float32)
        self.targets = torch.tensor(host.face_targets,device='cuda',dtype=torch.float32)
        self.damping = .001*torch.eye(6,device='cuda')
        self.up = torch.tensor([0.,0.,1.],device='cuda').expand(n,3)
        self.s = wp.to_torch(self.state)
        self.q = wp.to_torch(self.d.qpos)
        self.v = wp.to_torch(self.d.qvel)
        self.rq = wp.to_torch(self.ref.qpos)
        self.prev_reach = torch.zeros(n,device='cuda')
        self.prev_height = torch.zeros_like(self.prev_reach)
        self.prev_vertical = torch.zeros_like(self.prev_reach)
        self.mask = torch.ones(n,device='cuda',dtype=torch.bool)
        host.close()
        # Capture physics once. Each 50 Hz action advances twenty 1 kHz substeps.
        self.substep()
        with wp.ScopedCapture() as sub:
            self.substep()
        self.subgraph = sub.graph
        with wp.ScopedCapture() as fwd:
            mjw.forward(self.m,self.d)
        self.forward_graph = fwd.graph
        with wp.ScopedCapture() as kin:
            mjw.kinematics(self.m,self.ref)
        self.kin_graph = kin.graph
        self.reset(self.mask)
        wp.capture_launch(self.forward_graph)
        self.prev_reach.copy_(self.reach())
        self.obs = self.observe()
        self.tracker_actor = None
        if tracker is not None:
            from .tracking_policy import Policy
            checkpoint = torch.load(tracker, map_location='cpu')
            if not checkpoint['config'].get('forward_prior'):
                raise ValueError('Expected a tracker using reference-pose features')
            with torch.random.fork_rng(devices=[]):
                model = Policy(reference_features=True)
            model.load_state_dict(checkpoint['policy'])
            self.tracker_actor = model.actor.eval().requires_grad_(False).cuda()
            self.tracker_home = self.q.new_tensor(HOME)

    def substep(self):
        d,c = self.d,self.d.contact
        wp.launch(drive,self.n,inputs=[d.ctrl,d.qfrc_bias,self.ref.qpos,self.kp,self.goal,self.jaw])
        mjw.step(self.m,d)
        self.loads.zero_()
        mjw.contact_force(self.m,d,self.ids,False,self.force)
        wp.launch(classify,d.naconmax,inputs=[d.nacon,c.worldid,c.geom,c.frame,c.pos,self.force,
                                             d.site_xpos,d.site_xquat,self.loads])
        wp.launch(track,self.n,inputs=[self.loads,d.geom_xpos,d.xquat,d.site_xpos,d.site_xquat,self.z0,
                                      self.state,self.anchor,self.relative,self.best,d.nefc,d.nacon,d.naconmax,
                                      d.njmax,self.overflow,self.core,self.corner_radius,self.surface])

    def reset(self,mask):
        # The home robot and freely resting cuboid have the same settled state under
        # table-plane translations and yaw. Randomize the template entirely on GPU.
        rand = torch.rand((self.n,3),device='cuda')
        q = self.home.expand(self.n,-1).clone()
        q[:,0] = self.layout_center[0] + .05*self.layout_scale*(rand[:,0]-.5)
        q[:,1] = self.layout_center[1] + .09*self.layout_scale*(rand[:,1]-.5)
        half_yaw = (rand[:,2]-.5)*(torch.pi/4)*self.layout_scale
        q[:,3] = half_yaw.cos()
        q[:,4:6] = 0.
        q[:,6] = half_yaw.sin()
        for target,value in ((self.q,q),(self.rq,q),(self.v,self.home_vel),
                             (wp.to_torch(self.d.qacc_warmstart),self.home_warmstart),
                             (wp.to_torch(self.d.qfrc_bias),self.home_bias),(self.s,0),
                             (wp.to_torch(self.d.ctrl)[:,7:],self.home[14:16]),
                             (wp.to_torch(self.d.actuator_force)[:,7:],self.home_force)):
            target.copy_(torch.where(mask[:,None],value,target))
        for target,value in ((wp.to_torch(self.jaw),.038),(wp.to_torch(self.best),0.),
                             (self.prev_height,0.),(self.prev_vertical,0.)):
            target.masked_fill_(mask,value)

    def observe(self):
        return torch.cat((self.q[:,:14], self.v[:,6:13], self.q[:,14:16],
                          wp.to_torch(self.d.actuator_force)[:,7:]),dim=-1)

    def reach(self):
        pads = wp.to_torch(self.d.site_xpos)[:,1:3] - wp.to_torch(self.d.geom_xpos)[:,1,None]
        q = wp.to_torch(self.d.xquat)[:,1].clone()
        q[:,1:] *= -1
        local = rotate(q[:,None].expand(-1,2,-1),pads)
        err = ((local[:,0,None]-self.targets).norm(dim=-1) + (local[:,1,None]+self.targets).norm(dim=-1))*.5
        return 1.-torch.tanh(10*err.amin(dim=1))

    def command(self,a):
        wp.capture_launch(self.kin_graph)
        tilt = torch.cross(rotate(wp.to_torch(self.ref.site_xquat)[:,0],self.up),-self.up,dim=-1)
        delta = torch.cat((a[:,:3]*.008,tilt[:,:2]*.3,a[:,3:4]*.035),dim=1)
        if self.tracker_actor is None:
            increment = damped_joint_increment(self.ref, delta, self.damping)
        else:
            # Match tracking_domain.attach_tracker at the same pre-command state.
            ref_tip = wp.to_torch(self.ref.site_xpos)[:,0]
            tip = wp.to_torch(self.d.site_xpos)[:,0]
            actual_quat = wp.to_torch(self.d.site_xquat)[:,0]
            def yaw(quat):
                w, x, y, z = quat.unbind(1)
                return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            dyaw = yaw(wp.to_torch(self.ref.site_xquat)[:,0]) + delta[:,5] - yaw(actual_quat)
            q, ref = self.q[:,7:14], self.rq[:,7:14]
            obs = torch.cat((q-self.tracker_home, .2*self.v[:,6:13], 10*(ref-q),
                             (ref_tip+delta[:,:3]-tip)/.03, dyaw.sin()[:,None], dyaw.cos()[:,None],
                             rotate(actual_quat,self.up)[:,:2], a[:,:4], ref, delta),dim=1)
            with torch.no_grad():
                increment = .055*self.tracker_actor(obs)
        self.rq[:,7:14].add_(increment.clamp(-.055,.055)).clamp_(*self.limits)
        wp.to_torch(self.goal).copy_(.025*(a[:,4]+1))

    def step(self,action):
        self.command(action.clamp(-1,1))
        prev_t = self.s[:,TICK].clone()
        had_grasp = self.s[:,GRASP] != 0
        had_lift = self.s[:,LIFTOFF] != 0
        for _ in range(20):
            wp.capture_launch(self.subgraph)
        wp.capture_launch(self.forward_graph)
        pos = wp.to_torch(self.d.geom_xpos)[:,1]
        reach = self.reach()
        h = (pos[:,2]-wp.to_torch(self.z0))/.2
        secure = (self.s[:,STREAK]>=60) & (self.s[:,SUPPORT]==0)
        height = torch.where(secure,h.clamp(0,1),0.)
        grasp,lift,t = self.s[:,GRASP],self.s[:,LIFTOFF],self.s[:,TICK]
        airborne = secure & (lift>0)
        vertical = torch.where(airborne,height,0.)
        dt = (t-torch.maximum(prev_t,lift)).clamp_min(0)*.001
        drift = (pos[:,:2]-wp.to_torch(self.anchor)).norm(dim=1)
        cost = torch.where(airborne,dt*(drift-VerticalLift20Env.drift_deadband).clamp_min(0),0.)
        charged = (torch.where(lift>0,lift,t)-prev_t).clamp_min(0)*.001
        success = self.s[:,WON]>0
        lost = ((pos[:,2] < self.surface-.04) | (pos[:,:2] <= self.xy_min).any(1)
                | (pos[:,:2] >= self.xy_max).any(1))
        term = success|lost
        done = term|(t>=4000)
        reward = (reach-self.prev_reach + height-self.prev_height + vertical-self.prev_vertical
                  -VerticalLift20Env.drift_cost_per_m_s*cost - .25*charged
                  +.05*((grasp>0)&~had_grasp) + .2*((lift>0)&~had_lift) + 2.25*success - 3.*lost)
        stats = torch.stack((done,success,lost,self.s[:,TOUCHED],wp.to_torch(self.best),grasp*.001,
                             lift*.001,t*.001),1)
        terminal_obs = self.observe()
        self.prev_height.copy_(height)
        self.prev_vertical.copy_(vertical)
        self.reset(done)
        # Kinematics alone suffices for reach after a masked reset.
        mjw.kinematics(self.m,self.d)
        self.prev_reach.copy_(torch.where(done,self.reach(),reach))
        return self.observe(),reward,done,done&~term,terminal_obs,stats
