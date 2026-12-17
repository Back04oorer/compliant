"""Offline, paired 1 kHz MuJoCo-Warp rollouts. No control/driver integration."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .legion_data import ACK, Q, T, U, V, WIDTH, records, digest
from .mit_fp_vision import plant, FIT
from .residual_policy import spatial_force

BANK = Path('outputs/pose_student/compliant_transit_04/states.npz')
STEPS = 72
AMPLITUDES = (2,5,10,14,18,20)


class Plant:
    def __init__(self, n):
        wp.set_device('cuda:0')
        self.stream = wp.Stream('cuda:0')
        wp.set_stream(self.stream)
        torch.cuda.set_stream(wp.stream_to_torch(self.stream))
        e = plant()
        e.delayed_gripper()
        e.reset(seed=0)
        assert abs(e.model.opt.timestep-.001)<1e-9 and e.gravity_compensated
        self.body = e.model.body('gripper_base').id
        self.n = n
        self.surface = e.surface
        self.m = m = mjw.put_model(e.model)
        self.params = []
        for key in ('dof_armature','dof_frictionloss'):
            nominal = wp.to_torch(getattr(m,key)).clone()
            varied = nominal.repeat(2*n,1)
            setattr(m,key,wp.from_torch(varied))
            self.params.append((varied,nominal))
        self.d = d = mjw.put_data(e.model, e.data, nworld=2*n, nconmax=12, njmax=128)
        self.q,self.v,self.warm,self.u,self.force,self.tips = map(
            wp.to_torch,(d.qpos,d.qvel,d.qacc_warmstart,d.ctrl,d.xfrc_applied,d.site_xpos))
        self.q[:,:3] = self.q.new_tensor([2.,2.,1.])
        mjw.step(m,d)
        with wp.ScopedCapture() as cap:
            mjw.step(m,d)
        self.graph = cap.graph

    def run(self, a, load, onset, end, shift, varied, validation):
        n = self.n
        for (param,base),scale in zip(self.params,(.06,.12)):
            amp = scale*(1.25 if validation else 1.)
            diff = torch.empty(n,7,device='cuda').uniform_(-amp,amp)
            param[:,6:13] = base[:,6:13]*(1.+diff.repeat(2,1)*varied.repeat(2,1))
        self.q[:,:7] = self.q.new_tensor([2.,2.,1.,1.,0.,0.,0.])
        self.v.zero_()
        self.warm.zero_()
        self.force.zero_()
        self.u[:,:7] = self.q[:,7:14] = a[:,0,Q].repeat(2,1)
        self.v[:,6:13] = a[:,0,V].repeat(2,1)
        width = a[:,0,WIDTH].repeat(2)*.5
        self.q[:,14] = self.u[:,7] = width
        self.q[:,15] = self.u[:,8] = -width
        # The same target history and identified gains drive both worlds.
        # Only the first world receives a force at the wrist COM (never a torque).
        t = (a[:,:,T]*1000).round().long()
        switch = torch.maximum(t,(a[:,:,ACK]*1000+shift).round().long()).cummax(1).values
        steps = int(t[:,-1].max())+1
        ms = torch.arange(steps,device='cuda').expand(n,-1).contiguous()
        which = torch.searchsorted(switch,ms,right=True).T.contiguous()
        actions = torch.cat((a[:,0:1,Q],a[:,:,U]),1)
        row = torch.arange(n,device='cuda')
        out = torch.empty(steps,2*n,8,device='cuda')
        forces = self.force[:n,self.body,:3]
        for j in range(steps):
            out[j,:,:7] = self.q[:,7:14]
            out[j,:,7] = self.tips[:,0,2]-self.surface
            self.u[:,:7] = actions[row,which[j]].repeat(2,1)
            forces.copy_(load*((onset<=j)&(j<end))[:,None])
            wp.capture_launch(self.graph)
        out[0,:,7] = out[1,:,7]
        if not torch.isfinite(out).all() or self.d.nacon.numpy()[0] >= self.d.naconmax:
            raise RuntimeError('Unstable physics or insufficient contact buffer')
        return out


def timelines(root, part, steps):
    pool = []
    for a in records(root,part).values():
        # Never concatenate commands across trajectories. Pad by holding the final command.
        for begin in range(0,max(len(a)-steps+1,1),6):
            fragment = a[begin:begin+steps].copy()
            fragment[:,[T,ACK]] -= fragment[0,T]
            count = len(fragment)
            b = np.pad(fragment,((0,steps-count),(0,0)),mode='edge')
            if count<steps:
                dt = np.diff(fragment[:,T])
                b[count:,T] += np.resize(dt,steps-count).cumsum()
                b[count:,ACK] = b[count:,T]+np.resize(fragment[:,ACK]-fragment[:,T],steps-count)
            pool.append(np.c_[b,np.arange(steps)<count])
    if not pool:
        raise ValueError(part)
    return torch.as_tensor(np.stack(pool),device='cuda',dtype=torch.float32)


def directions(n, validation):
    rnd = lambda: torch.rand(n,device='cuda')
    angle = rnd()*2*torch.pi
    magnitude = rnd()*20.
    if validation:
        magnitude = magnitude.new_tensor(AMPLITUDES)[torch.arange(n,device='cuda')%6]
    else:
        magnitude = torch.where(rnd()<.26, .15+3.85*rnd(), magnitude)
    xy = torch.stack((angle.cos(),angle.sin()),1)*magnitude[:,None]
    return spatial_force(xy,rnd(),rnd())


@torch.no_grad()
def batch(world, reference, bank, cfg, part):
    n = world.n
    validation = part!='train'
    def rand(*tail):
        return torch.rand(n,*tail,device='cuda')
    a = reference[torch.randint(len(reference),(n,),device='cuda')]
    t = (a[:,:,T]*1000).round().long()
    source = rand()
    # Three families: measured motion plus a paired simulated perturbation,
    # direct simulation of recorded MIT targets, and new motions from the frozen prior's state bank.
    hybrid = source < .36
    random_motion = source >= .64
    b = bank[torch.randint(len(bank),(n,),device='cuda')]
    select = random_motion[:,None]
    a[:,0,Q] = torch.where(select,b[:,:7],a[:,0,Q])
    a[:,0,V] = torch.where(select,b[:,7:14],a[:,0,V])
    p = t[:,:,None]*.001
    trend = b[:,None,7:14]*(.02+.12*rand(1,1))
    wave = (rand(1,7)*2-1)*.12
    target = b[:,None,:7]+trend+wave*torch.sin(p*(2.+9.*rand(1,1))+rand(1,7)*2)
    # Random pauses and direction changes are independent of the external load.
    target += (p>rand(1,1)*.62)*(rand(1,7)*2-1)*.09
    a[:,:,U] = torch.where(select[:,:,None],target,a[:,:,U])
    load = directions(n,validation)
    clean = rand()<.22
    load[clean] = 0.
    horizon = t[:,-1].clone()
    limit = (a[:,:,-1].sum(1).long()-1).clamp_min(0)
    ids = torch.arange(n,device='cuda')
    horizon = torch.where(hybrid,t[ids,limit],horizon)
    onset = (40.+rand()*(horizon*.60-40.).clamp_min(0)).long()
    length = torch.where(rand()<.36,torch.full_like(onset,2000), (15+rand()*550).long())
    end = onset+length
    varied = (rand(1)>.25).float()
    shift = cfg['shift_ms']+(rand(1)-.5)*(8 if validation else 6)
    immediate = (rand(1)<.20)&(~hybrid[:,None])
    a[:,:,ACK] = torch.where(immediate,a[:,:,T],a[:,:,ACK])
    shift = torch.where(immediate,0.,shift)
    out = world.run(a,load,onset,end,shift,varied,validation)
    # Asynchronous encoder pairs, 1 ms integration. Use only states at or before
    # the controller observation. Angles are quantized to 0.001 degree.
    pair = torch.tensor([0,0,1,1,2,2,3],device='cuda')
    ts = t[:,:,None]-(rand(1,4)*1.9+rand(STEPS,4)*1.7).long()[:,:,pair]
    window = (cfg['window_ms']+(rand(STEPS,4)*6.-3.).round()).long()[:,:,pair]
    def measured(offset):
        index = torch.arange(7,device='cuda')
        now = out[ts.clamp_min(0),ids[:,None,None]+offset,index]
        past = out[(ts-window).clamp_min(0),ids[:,None,None]+offset,index]
        v = (now-past)*(1000./window)+(window-ts.clamp_min(0)).clamp_min(0)/window*a[:,0:1,V]
        return now,v
    q,v = measured(0)
    q0,v0 = measured(n)
    noise = 1.74532925e-5
    q = torch.where(hybrid[:,None,None],a[:,:,Q]+(q-q0),(q/noise).round()*noise)
    v = torch.where(hybrid[:,None,None],a[:,:,V]+(v-v0),v+torch.randn_like(v)*.002)
    a[:,:,Q], a[:,:,V] = q,v
    # Exclude motions near the table and after first approach, including in the paired reference.
    zmin = torch.minimum(out[:,:n,7],out[:,n:,7])
    valid = (zmin.cummin(0).values[t,ids[:,None]]>.032)&(~hybrid[:,None]|a[:,:,-1].bool())
    label = load[:,None,:]*((t>onset[:,None])&(t<=end[:,None]))[:,:,None]
    # Infer a reference independently from observable initial conditions, past
    # commands and their ACKs, never from the paired ground truth or simulated shift.
    del out
    align = (a[:,:,ACK]>a[:,:,T]).float()*cfg['shift_ms']
    nominal = world.run(a,load*0,onset*0,end*0,align,varied*0,False)
    base = nominal[t,ids[:,None],:7]
    window = cfg['window_ms']
    past = nominal[(t-window).clamp_min(0),ids[:,None],:7]
    speed = (base-past)*(1000/window)+(window-t).clamp_min(0)[:,:,None]/window*a[:,0:1,V]
    raw = torch.cat((a[:,:,:23],q-base,v-speed),2)
    return dict(raw=raw, force=label, valid=valid, source=source,
                onset=onset,end=end,load=load,shift=shift[:,0])


def main(args):
    torch.manual_seed(args.seed)
    root = args.root
    cfg = json.loads((root/'alignment.json').read_text())
    path = args.out
    path.mkdir(parents=True,exist_ok=False)
    (path/'settings.json').write_text(json.dumps(dict(seed=args.seed, pairs=args.pairs, bank=digest(BANK),
        fit=digest(FIT), code=digest(Path(__file__)), alignment=digest(root/'alignment.json')),indent=2)+'\n')
    world = Plant(args.pairs)
    bank = np.load(BANK)
    if str(bank['fit']) != digest(FIT):
        raise ValueError('Dynamics mismatch')
    b = torch.as_tensor(np.c_[bank['q'][:,7:14],bank['v'][:,6:13]],device='cuda',dtype=torch.float32)
    for part, subset, reps in [('train',b[:-1024],args.batches),('valid',b[-1024:-512],1),('test',b[-512:],1)]:
        reference = timelines(root, part, STEPS)
        for i in range(reps):
            ts = perf_counter()
            d = {k:v.cpu() for k,v in batch(world,reference,subset,cfg,part).items()}
            torch.save(d,path/f'{part}_{i:02d}.pt')
            print(part,i, int(d['valid'].sum()), 'frames',round(perf_counter()-ts,2),'s',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--pairs',type=int,default=4096)
    cli.add_argument('--batches',type=int,default=10)
    cli.add_argument('--seed',type=int,default=121579)
    main(cli.parse_args())
