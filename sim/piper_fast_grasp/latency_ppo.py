"""Offline delayed TopCam training. Reuse MIT PPO's observations, IK, rewards and PPO loss."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import multiprocessing as mp
from collections import deque
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn

from . import mit_ppo as p
from .mit_fp_vision import FIT, GRIPPER
from .mit_student import TOPCAM_LIFT, TOPCAM_SCENE, digest, load, wide_workspace

ROOT = Path('outputs/pose_student/latency_09')
BASE = Path('outputs/pose_student/topcam_center_20x30_02/fit/student.pt')
SOURCE = Path('outputs/pose_student/topcam_center_20x30_01')
NOMINAL = (10, 78., 2, 160., 90)
SLOW = (14, 125., 3, 140., 110)


def sample(seed, level=1.):
    rng = np.random.default_rng([seed, 9309])
    if rng.random() < .15:
        return NOMINAL
    # ms per command, jaw time constant (ms), FIFO delay, full-opening speed
    # (mm/s), visual age (ms). Physical integration remains at 1 kHz.
    dt = round(1000/rng.uniform(60,100))
    tau = rng.uniform(60,160)
    delay = int(rng.integers(1,6))
    speed = rng.uniform(100,180)
    return (dt, 78+level*(tau-78), round(2+level*(delay-2)),
            160+level*(speed-160), int(rng.integers(60,151)))


class Delayed(p.Sampler):
    lift_feedback = TOPCAM_LIFT
    profile = NOMINAL
    fp = None

    def __init__(self):
        self.gripper_config = GRIPPER
        self.ms = 10
        super().__init__(ROOT/'latency.so', 100, TOPCAM_SCENE)
        self.apply_arm_fit(json.loads(FIT.read_text())['parameters'])
        self.pad_reward = self.wide = True
        wide_workspace(self, centered=True)
        self.advance_slew = self.library.advance_slew_ticks
        self.advance_slew.argtypes = [*self.advance.argtypes, ctypes.c_double]
        self.advance_slew.restype = None

    @property
    def period(self):
        return self.ms*.001

    def reset(self, *, seed, options=None):
        self.ms, tau, delay, speed, self.age = self.profile
        self.finger_step = speed*.0000005
        self.delayed_gripper(tau, delay)
        self.visual = deque()
        self.initial = True
        out = super().reset(seed=seed, options=options)
        # None retains Plant's registration jitter, True requests the oracle,
        # and a seven-vector is a cached FoundationPose registration.
        if self.fp is not None:
            self.bias[:] = 0.
            if self.fp is not True:
                self.seen = np.array(self.fp)
        self.initial = False
        return out

    def new_camera_frame(self, step):
        return step == 0 or step*self.ms*30//1000 != (step-1)*self.ms*30//1000

    def _observe(self):
        # Repeated frames are not new camera measurements. The deployed actor
        # locks XY/yaw at registration, so subsequent delay affects monitoring.
        old = None if self.initial else self.seen
        obs = super()._observe()
        if old is not None:
            if self.new_camera_frame(self.steps):
                self.visual.append((self.steps*self.ms+self.age, self.seen.copy()))
            self.seen = old
            while self.visual and self.visual[0][0] <= self.steps*self.ms:
                self.seen = self.visual.popleft()[1]
            obs[:7] = self.seen
        return obs

    def _advance(self, args):
        self._arm_control(self.target[:7])
        self.advance_slew(*args, self.ms, self.finger_step)


def init():
    p.env = Delayed()


def roll(job):
    seed, weights, sigma, profile, fp, spread, horizon = job
    p.env.profile, p.env.fp = profile, fp
    return p.episode((seed, weights, sigma, horizon, spread, 1., True))


def parameters(actor):
    return [v.detach().cpu().numpy() for v in actor.parameters()]


def gaussian(path):
    actor = load(path).train()
    with torch.no_grad():
        actor[-1].weight.div_(torch.tensor(p.UNITS)[:, None])
        actor[-1].bias.div_(torch.tensor(p.UNITS))
    return actor


def metrics(data):
    v = np.mean([d[-1] for d in data],0)
    return dict(zip(('reward','grip','height','pass','top_or_fail','length'),
                    v[[0,3,5,6,7,9]].round(4).tolist()))


def export(actor, steps):
    out = p.export(actor.cpu(),steps,100,TOPCAM_SCENE,True,True)
    out.update(lift_feedback=TOPCAM_LIFT)
    return out


def perturb(weights, d):
    """Low-dimensional parameter noise held for an entire trajectory.

    Explore the existing MLP's sensitivities to opening, motion and height.
    There are no new inputs or operations at inference.
    """
    w, b, w2, b2, head, bias = weights
    w1, b1, last = w.copy(), b.copy(), bias.copy()
    b1 += .27*d[0]*w[:,7] + .045*d[1]*w[:,2] + .075*d[2]*w[:,8]
    w1[:,7] *= 1+.16*d[3]
    w1[:,3:6] *= 1+.13*d[4]
    last[2] += .095*d[5]
    last[4] += .08*d[6]
    return [w1, b1, w2, b2, head, last]


def explore(pool, args, source, out):
    """One Gaussian action per episode, PPO clip using unmodified full returns."""
    weights = parameters(gaussian(source))
    mean = torch.zeros(7,device='cuda')
    sigma = np.zeros(5,dtype='f')
    steps = 0
    for i in range(args.iters+1):
        if i % args.every == 0 or i == args.iters:
            w = perturb(weights,mean.cpu().numpy())
            frozen = p.network()
            with torch.no_grad():
                for dst, src in zip(frozen.parameters(), w):
                    dst.copy_(torch.from_numpy(src))
            p.save(out/f'ppo_{i:03d}.pt',export(frozen,steps))
            jobs = [(712000+j,w,sigma,profile,True,1.,365)
                    for j in range(args.val) for profile in (NOMINAL,SLOW,sample(701000+j))]
            rows = list(pool.map(roll,jobs,chunksize=1))
            result = dict(i=i,steps=steps,mean=mean.tolist(),
                          **{name:metrics(rows[j::3]) for j,name in enumerate(('nominal','slow','random'))})
            with (out/'val.jsonl').open('a') as f:
                print(json.dumps(result),file=f)
            print('val',i,steps,*[result[k]['pass'] for k in ('nominal','slow','random')],mean.cpu().numpy().round(3),flush=True)
        if i == args.iters:
            break
        scale = args.noise*(.10+.90*(1-i/args.iters)**2)
        eps = torch.randn(args.batch//2,len(mean),device='cuda')
        eps = torch.cat([eps,-eps])
        jobs = []
        for j,d in enumerate((mean+scale*eps).cpu().numpy()):
            seed = args.seed*100000+i*args.batch+j%(args.batch//2)
            profile = SLOW if seed%4==0 else sample(seed)
            if args.balance and seed%4 == 1:
                profile = NOMINAL
            jobs.append((seed,perturb(weights,d),sigma,profile,True,1.,365))
        rows = list(pool.map(roll,jobs,chunksize=1))
        steps += sum(len(row[0]) for row in rows)
        returns = torch.tensor([float(r[-1][0]) for r in rows],device='cuda')
        adv = (returns-returns.mean())/(returns.std()+1e-6)
        shift = torch.zeros_like(mean,requires_grad=True)
        opt = torch.optim.Adam([shift], lr=.06)
        for _ in range(args.epochs):
            ratio = (eps @ shift - .5*shift.square().sum()).exp()
            obj = torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
            opt.zero_grad()
            (-obj.mean()).backward()
            opt.step()
        mean += scale*shift.detach()
        with (out/'train.jsonl').open('a') as f:
            print(json.dumps(dict(i=i+1,steps=steps,mean=mean.tolist(),**metrics(rows))),file=f)


def train(args):
    if args.explore and (args.batch < 2 or args.batch%2):
        raise ValueError('Paired perturbations require a positive even batch size')
    if args.noise <= 0 or min(args.iters,args.val,args.every,args.workers,args.epochs,args.batch) < 1:
        raise ValueError('Positive training parameters required')
    out = ROOT/args.run
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    source = args.source
    if digest(FIT)!=p.FIT_SHA256 or digest(BASE)!='0cd793f3566225bca8e64fffba1ea7b7f8cfa8d9d649631a6dd9354127e3113d':
        raise ValueError('Baseline mismatch')
    (out/'config.json').write_text(json.dumps(dict(vars(args),source_sha256=digest(source)),default=str,indent=2))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('forkserver'),initializer=init) as pool:
        torch.manual_seed(args.seed)
        device = 'cuda'
        print(torch.cuda.get_device_name(),mujoco.__version__,source,flush=True)
        if args.explore:
            return explore(pool,args,source,out)
        actor = gaussian(source).to(device)
        critic = nn.Sequential(nn.Linear(12,96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,1)).to(device)
        opt = torch.optim.Adam(actor.parameters(), lr=args.lr,eps=1e-5)
        vopt = torch.optim.Adam(critic.parameters(), lr=.002)
        start = monotonic()
        steps = 0
        for i in range(args.iters+1):
            weights = parameters(actor)
            if i % args.every == 0 or i == args.iters:
                frozen = p.network()
                frozen.load_state_dict(actor.state_dict())
                p.save(out/f'ppo_{i:03d}.pt',export(frozen,steps))
                jobs = [(712000+j,weights,np.zeros(5,dtype='f'),profile,None,1.,365)
                        for j in range(args.val) for profile in (NOMINAL,SLOW,sample(701000+j))]
                val = list(pool.map(roll,jobs,chunksize=1))
                result = dict(i=i,steps=steps,seconds=round(monotonic()-start,2),
                              **{name:metrics(val[j::3]) for j,name in enumerate(('nominal','slow','random'))})
                with (out/'val.jsonl').open('a') as f:
                    print(json.dumps(result),file=f)
                print('val',i,steps,*[result[k]['pass'] for k in ('nominal','slow','random')],result['seconds'],flush=True)
            if i==args.iters:
                break
            ratio=i/args.iters
            scale=1.-.65*ratio
            level=min(1.,.45+2*ratio)
            opt.param_groups[0]['lr']=args.lr*scale
            sigma=np.array([.014,.014,.10,.014,.046],dtype='f')*scale*args.noise
            jobs=[]
            for j in range(args.batch):
                seed=args.seed*100000+i*args.batch+j
                profile = sample(seed,level)
                if args.balance and seed%4<2:
                    profile = (NOMINAL,SLOW)[seed%4]
                jobs.append((seed,weights,sigma,profile,True if args.balance else None,1.,340))
            batch = list(pool.map(roll,jobs,chunksize=1))
            n,kl,_ = p.update(batch,actor,critic,sigma,opt,vopt,args.epochs,p.GAMMA**.5,p.LAMBDA**.5)
            steps+=n
            log=dict(i=i+1,steps=steps,kl=round(kl,5),level=level,**metrics(batch))
            with (out/'train.jsonl').open('a') as f:
                print(json.dumps(log),file=f)
            if i%5==0:
                print(log,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('--explore',action='store_true')
    cli.add_argument('--balance',action='store_true')
    cli.add_argument('--noise',type=float,default=1.)
    cli.add_argument('--source',type=Path,default=BASE)
    cli.add_argument('--seed',type=int,default=9401)
    cli.add_argument('--workers',type=int,default=18)
    cli.add_argument('--batch',type=int,default=48)
    cli.add_argument('--val',type=int,default=16)
    cli.add_argument('--iters',type=int,default=120)
    cli.add_argument('--every',type=int,default=10)
    cli.add_argument('--lr',type=float,default=.000055)
    cli.add_argument('--epochs',type=int,default=4)
    train(cli.parse_args())
