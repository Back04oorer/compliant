"""Offline paired evaluation of the frozen Legion recovery with and without a GRU veto."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import importlib.util
import json
from multiprocessing import get_context

import h5py
import numpy as np
import torch

from .impedance_eval import DATA, RUN, Scenario, Twin, load_model, profile, simulate
from .release_data import OUT, POSES, SOFT
from .release_model import ReleaseNet, features


def reference(trend=False):
    if trend:
        path = OUT/'trend_control.py'
        digest = 'a894fd8256fd4a0869c9a13cc49d38be8d9c13785b364a606b7f8449fbb5cae0'
    else:
        path = OUT/'legion_control.py'
        digest = '44801e4dc9f929044cb7b0ade049f42205dea9b64682612e0e19700c21809a47'
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Reference snapshot changed')
    spec = importlib.util.spec_from_file_location('reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Gate if trend else module.Recovery


class Stream:
    def __init__(self, net):
        self.net = net
        self.history = deque(maxlen=31)
        self.hidden = None
        self.initial = None

    @torch.inference_mode()
    def update(self, q, cmd, motor):
        self.history.append(q.copy())
        if self.initial is None:
            self.initial = motor.copy()
        positions = torch.from_numpy(np.stack(self.history,1)).float()
        tau = torch.from_numpy(np.stack((self.initial,motor),1)).float()
        x = features(positions, tau[:,[0] + [1]*(len(self.history)-1)], torch.from_numpy(cmd).float())
        pred, self.hidden = self.net(x[:,-1:],self.hidden)
        return pred[:,0,0].sigmoid().numpy()


class Policy:
    def __init__(self, n, recovery, model=None, quiet=12):
        self.controllers = [recovery() for _ in range(n)]
        self.stream = Stream(model) if model is not None else None
        self.free = np.zeros(n,dtype=int)
        self.quiet = quiet
        self.probs = []

    def __call__(self, q, cmd, motor, residual):
        if self.stream:
            prob = self.stream.update(q,cmd,motor)
            self.probs.append(prob)
            self.free = np.where(prob<.20,self.free+1,0)
        ratio = []
        for i,c in enumerate(self.controllers):
            # Delay entry only. At elapsed=0 all original checks still run.
            if (self.stream and c.start is not None and c.k==SOFT
                    and c.tick+1 > c.quiet_until and self.free[i]<self.quiet):
                if c.tick+1-c.start > 200:
                    c._clear(c.best)
                else:
                    c.quiet_until = c.tick+1
            ratio.append(c.update(q[i],cmd[i],residual[i]))
        return np.array(ratio)


def waves():
    yield 'pulse',[(0,10),(50,10)]
    yield 'gradual',[(0,0),(120,10),(150,10),(300,0)]
    yield 'slow',[(0,0),(180,10),(220,10),(520,0)]
    yield 'partial',[(0,10),(49,10),(50,3),(180,3)]
    yield 'wave',[(0,0),(85,11),(165,2),(245,2),(295,8),(370,1.5),(445,1.5),(495,9),(545,0)]
    yield 'sine',[(a,6-4*np.cos(a*2*np.pi/100)) for a in range(401)]
    yield 'reverse',[(0,0),(50,10),(160,-8),(280,9),(390,-7),(460,0)]
    yield 'gap',[(0,10),(50,10),(51,0),(130,0),(140,10),(190,10)]
    yield 'none',[(0,0),(290,0)]


def init():
    global twin, predictor, model, recovery
    torch.set_num_threads(1)
    twin = Twin()
    with h5py.File(DATA) as f:
        predictor = load_model(RUN, profile('mit',f.attrs['binding']))
    model = ReleaseNet().eval()
    model.load_state_dict(torch.load(OUT/'best.pt', map_location='cpu', weights_only=True)['model'])
    recovery = reference()


def run(j, variant, offset, n, quiet):
    name, points = list(waves())[j]
    bank = np.load(POSES)
    q, u = (bank[k][offset:offset+n] for k in ('q','direction'))
    t, y = np.array(points).T
    s = int(t[-1])+int(y[-1]!=0)+70
    w = np.zeros(s+220)
    w[70:s] = np.interp(np.arange(s-70),t,y)
    case = Scenario(name,q,w[:,None,None]*u[None],.03)
    policy = Policy(n,reference(True) if variant=="trend" else recovery,model if variant=='gru' else None,quiet)
    r = simulate(twin,case,predictor,noise_seed=314+offset+j,gain_policy=policy)
    path = OUT/f'eval_{offset}_{quiet}'
    path.mkdir(exist_ok=True)
    np.savez(path/f'{variant}_{name}.npz',w=w,s=s,cmd=q,direction=u,
             p=np.asarray(policy.probs)[-len(w):],**r)
    hard = r['k']>SOFT+1e-6
    on = np.abs(w)>1e-6
    rise = hard & ~np.vstack([np.zeros_like(hard[:1]),hard[:-1]])
    hit = hard[s:].any(0)
    err = np.linalg.norm(r['xyz'][s+199],axis=1)
    lo, hi = twin.model.jnt_range[twin.qa].T
    return dict(name=name,variant=variant,n=n,overlap=int(hard[on].any(0).sum()),
                early=int(rise[on].any(0).sum()),post=int(hit.sum()),
                new_ramp=int(rise[s:].any(0).sum()),any_ramp=int(hard.any(0).sum()),
                outside=int(((r['q']<lo)|(r['q']>hi)).any(axis=(0,2)).sum()),
                delay_ms=float(np.median(hard[s:].argmax(0)[hit])*10) if hit.any() else None,
                median_mm=float(np.median(err)),p95_mm=float(np.percentile(err,95)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--offset', type=int, default=256)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--quiet', type=int, default=12)
    parser.add_argument('--trend', action='store_true', help='evaluate the previous motion heuristic separately')
    args = parser.parse_args()
    variants = ('trend',) if args.trend else ('gru','base')
    report = 'trend.json' if args.trend else 'summary.json'
    assert 0 <= args.offset and args.size>0 and args.offset+args.size<=384
    results = []
    with ProcessPoolExecutor(args.workers,mp_context=get_context('spawn'),initializer=init) as pool:
        jobs = [pool.submit(run,j,v,args.offset,args.size,args.quiet)
                for j in [4,2,6,3,7,5,1,0,8] for v in variants]
        for job in as_completed(jobs):
            row = job.result()
            print(json.dumps(row),flush=True)
            results.append(row)
    (OUT/f'eval_{args.offset}_{args.quiet}'/report).write_text(json.dumps(results,indent=2)+'\n')
