"""Offline parameter-space PPO on archived registration and feedback timing.
Only ordinary Student weights are exported. No extra phase, observation or control rule.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from collections import deque
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from . import latency_ppo as train, mit_fp_distill as fp, mit_ppo as p
from .legion_data import ACK, T
from .timing_fit import ROOT

FITTED = (14,76.,1,160.,80)
MEDIUM = (14,110.,2,160.,90)
STRESS = (14,140.,2,160.,90)
PROFILES = (train.NOMINAL,FITTED,MEDIUM,STRESS)
PREVIOUS = train.ROOT/'fitB/dagger_student.pt'
HISTORY = Path('outputs/pose_student/legion_observer_08/ref_test.npz')


class TimingPlant(train.Delayed):
    """Approximate the deployment joint history at policy time, including repeated stamps."""
    lagged = True

    def __init__(self):
        super().__init__()
        with np.load(HISTORY) as archive:
            self.ages = np.concatenate([np.rint((v[:,ACK]-v[:,T])*1000).astype(int)+2
                                        for k,v in archive.items() if k.startswith('20261215_') and len(v)])

    def reset(self,*,seed,options=None):
        out = super().reset(seed=seed,options=options)
        rng = np.random.default_rng(seed+407)
        self.clock = np.roll(self.ages, int(rng.integers(len(self.ages))))
        rng.integers(25,32,size=(1200,4))  # Keep the same RNG sequence as audit.py.
        self.lags = rng.integers(0,3,size=(1200,4))[:,[0,0,1,1,2,2,3]]
        self.history = deque([self.q.copy()]*4,maxlen=4)
        self.idx = np.arange(7)
        return out

    def _advance(self,args):
        super()._advance(args)
        self.history.append(self.q.copy())

    def feedback(self):
        q,width = super().feedback()
        if self.lagged:
            # Interpolate the last few positions without a new per-ms callback.
            age = self.clock[self.steps%len(self.clock)] + self.lags[self.steps]
            age = np.clip(age,0,3*self.ms)
            k = np.minimum(age//self.ms,2)
            t = age/self.ms-k
            h = np.asarray(self.history)
            q = h[3-k,self.idx]*(1-t)+h[2-k,self.idx]*t
            q = np.deg2rad(np.round(np.rad2deg(q),3))
        return q,width


def initialize():
    p.env = TimingPlant()


class Samplers:
    """Replay an identical, uncommitted batch after a native worker exit."""
    def __init__(self,workers):
        self.workers = workers
        self.pool = None
        self.restarts = 0

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True,cancel_futures=True)
            self.pool = None

    def map(self,fn,jobs):
        jobs = list(jobs)
        for attempt in range(2):
            if self.pool is None:
                self.pool = ProcessPoolExecutor(self.workers,mp_context=mp.get_context('forkserver'),
                                                initializer=initialize)
            try:
                return list(self.pool.map(fn,jobs))
            except BrokenProcessPool:
                self.close()
                if attempt or self.restarts>=3:
                    raise
                self.restarts += 1
                print('Replaying unchanged batch after worker exit',self.restarts,flush=True)


def rollout(job):
    w, row, profile, lagged, collect = job
    p.env.lagged = lagged
    result = train.roll((row['seed'],w,np.zeros(5,dtype='f'),profile,row['estimate'],1.,355))
    if collect:
        return result[0]
    return result[-1]


def directions(weights, observations, device, expanded=False):
    """Fit a compact basis for exploration on hidden activations.
    Use a smooth envelope around the bottom portion of the recorded trajectories.
    The targets below are directions of zero-mean noise, never policy labels.
    """
    w,b,v,c,*_ = (torch.as_tensor(a,dtype=torch.float64,device=device) for a in weights)
    x = torch.as_tensor(observations,dtype=w.dtype,device=device)
    h = torch.tanh(torch.tanh(x@w.T+b)@v.T+c)
    h = torch.cat((h,torch.ones_like(x[:,:1])),1)
    z = (x[:,2]-.2)*2
    width = x[:,7]-.35
    vz = x[:,5]
    envelope = torch.exp(-.5*z.square())
    columns = [torch.ones_like(z),width,z,vz,x[:,8]-.35,z*width,vz*width]
    if expanded:
        columns += [x[:,0],x[:,1],x[:,6],x[:,10],x[:,11]]
    y = envelope[:,None]*torch.stack(columns,dim=1)
    reg = torch.eye(h.shape[1],device=device,dtype=h.dtype)
    beta = torch.linalg.solve(h.T@h+.12*reg,h.T@y)
    return beta.T.float().cpu().numpy()


def perturb(weights, basis, d, jaw, align=False, curved=False):
    result = weights.copy()
    head,last = weights[-2].copy(),weights[-1].copy()
    delta = d[:len(basis)] @ basis
    head[2] += .18*delta[:-1]
    last[2] += .18*delta[-1]
    if jaw:
        delta = d[len(basis):len(basis)+3] @ basis[:3]
        head[4] += .037*delta[:-1]
        last[4] += .037*delta[-1]
    if curved:
        # Correlate exploration of the new response curves with the intercept
        # to minimize disruption of the initial approach.
        start = len(basis)+3*int(jaw)
        coeff = d[start:start+5]*np.array([.25,.16,.13,.13,.13])
        head[2,59:] -= coeff
        last[2] += .76*coeff[[0,1,2,4]].sum()
    if align:
        # Jointly search translation, yaw and opening sensitivity. As with
        # vertical motion, these are constant weight updates, not runtime terms.
        last[[0,1,3]] += d[-6:-3]*np.array([.12,.12,.34])
        result[1] = weights[1] + .22*d[-3]*weights[0][:,6]
        head[0] += .10*d[-2]*basis[0,:-1]
        head[1] += .10*d[-1]*basis[0,:-1]
        last[:2] += .10*d[-2:]*basis[0,-1]
    result[-2:] = [head,last]
    return result


def save(path,w,steps,source,*,method='PPO'):
    net = p.network()
    with torch.no_grad():
        for param,value in zip(net.parameters(),w):
            param.copy_(torch.as_tensor(value))
    payload = train.export(net,steps)
    payload.update(algorithm=method,source_sha256=train.digest(source))
    if method=='PPO':
        payload['exploration']='paired Gaussian perturbations of episode parameters'
    p.save(path,payload)


def update(eps, rewards):
    # Opposite perturbations have the same layout and timing. The paired
    # return difference removes between-layout variance.
    plus, minus = rewards.chunk(2)
    adv = torch.cat([plus-minus,minus-plus])
    adv = adv / adv.std().clamp_min(1e-6)
    shift = torch.zeros_like(eps[0],requires_grad=True)
    opt = torch.optim.Adam([shift],lr=.055)
    for _ in range(4):
        ratio = (eps @ shift - .5*shift.square().sum()).exp()
        obj = torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
        opt.zero_grad()
        (-obj.mean()).backward()
        opt.step()
    return shift.detach()


def profile_for(i,rng):
    # Anchor regular cadence and the observed 14 ms/P timing. Retain slow
    # gripper stress cases and randomize the remaining rollouts.
    if i%6<4:
        return PROFILES[i%6]
    if i%6==4:
        return (11,float(rng.uniform(62,76)),1,160.,80)
    return train.sample(int(rng.integers(10**7)))


def run(pool,args):
    out = ROOT/args.run
    out.mkdir(exist_ok=False,parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2,default=str))
    w = train.parameters(train.gaussian(args.source))
    rows,val = ([r for r in fp.cases(train.SOURCE/'poses',split,centered=True) if 'estimate' in r]
                for split in ('train','validation'))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = 'cuda'
    print(torch.cuda.get_device_name(),args.source,flush=True)
    if args.curved:
        basis = np.load(args.source.parent/'basis.npy')
        if basis.shape!=(7,65):
            raise ValueError('Expected seven directions on 64 activations and bias')
    else:
        obs = pool.map(rollout,[(w,rows[i],PROFILES[i%4],bool(i%8<4),True) for i in range(80)])
        basis = directions(w,np.concatenate(obs),dev,args.expanded)
    np.save(out/'basis.npy',basis)
    mean = torch.zeros(len(basis)+3*int(args.jaw)+6*int(args.align)+5*int(args.curved),device=dev)
    if args.curved:
        # Initial search point selected on the train layouts only.
        mean[:7] = mean.new_tensor(args.start[:7])
        mean[7+3*int(args.jaw)] = args.start[7]
    steps = 0
    for i in range(args.iters+1):
        if i%args.every==0 or i==args.iters:
            current = perturb(w,basis,mean.cpu().numpy(),args.jaw,args.align,args.curved)
            method = 'PPO' if i else ('distillation + parameter search' if args.curved else 'initialization')
            save(out/f'ppo_{i:03d}.pt',current,steps,args.source,method=method)
            jobs = [(current,r,f,True,False) for r in val[:args.val] for f in PROFILES]
            stats = np.asarray(list(pool.map(rollout,jobs))).reshape(-1,4,12)
            record = dict(i=i,steps=steps,mean=mean.tolist(),passed=stats[:,:,6].sum(0).tolist(),
                          grip=stats[:,:,3].sum(0).tolist(),returns=stats[:,:,0].mean(0).tolist())
            with (out/'validation.jsonl').open('a') as file:
                print(json.dumps(record),file=file)
            print('val',i,steps,record['passed'],np.round(record['returns'],1),flush=True)
        if i == args.iters:
            break
        scale = args.noise*(.18+.82*(1-i/args.iters)**1.4)
        eps = torch.randn(args.pairs,len(mean),device=dev)
        eps = torch.cat([eps,-eps])
        cases = [(rows[rng.integers(len(rows))],profile_for(j,rng),rng.random()<.8,False)
                 for j in range(args.pairs)]
        jobs = [(perturb(w,basis,d,args.jaw,args.align,args.curved),*cases[j%args.pairs])
                for j,d in enumerate((mean+eps*scale).cpu().numpy())]
        scores = np.array(list(pool.map(rollout,jobs)))
        steps += int(scores[:,9].sum())
        returns = torch.as_tensor(scores[:,0],dtype=eps.dtype,device=dev)
        mean += scale*update(eps,returns)
        with (out/'train.jsonl').open('a') as file:
            print(json.dumps(dict(i=i+1,steps=steps,mean=mean.tolist(),reward=float(returns.mean()),
                                  passed=float(scores[:,6].mean()))),file=file)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('--source',type=Path,default=PREVIOUS)
    cli.add_argument('--workers',type=int,default=18)
    cli.add_argument('--seed',type=int,default=1021)
    cli.add_argument('--iters',type=int,default=65)
    cli.add_argument('--pairs',type=int,default=30)
    cli.add_argument('--val',type=int,default=16)
    cli.add_argument('--every',type=int,default=5)
    cli.add_argument('--noise',type=float,default=1.)
    cli.add_argument('--jaw',action='store_true')
    cli.add_argument('--expanded',action='store_true')
    cli.add_argument('--align',action='store_true')
    cli.add_argument('--curved',action='store_true')
    cli.add_argument('--start',nargs=8,type=float,default=[-.3,5.4,-2.,-1.,-.5,0.,-1.,2.])
    args = cli.parse_args()
    if args.curved and (args.expanded or args.source.name!='init.pt'):
        cli.error('--curved requires the original timing_search init.pt and its seven-direction basis')
    torch.set_num_threads(1)
    pool = Samplers(args.workers)
    try:
        run(pool,args)
    finally:
        pool.close()
