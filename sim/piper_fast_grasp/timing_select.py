"""Fine-tune a PPO checkpoint with paired parameter search on train layouts only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import timing_ppo as t
from .timing_fit import ROOT


def adjust(weights, delta):
    # Pure network parameters. Each candidate gets the identical set of cases.
    result = [x.copy() for x in weights]
    result[-1] += delta[:5]*np.array([.045,.055,.024,.10,.043])
    result[1] += .055*delta[5]*weights[0][:,6]
    result[0][:,5] *= 1.+.055*delta[6]
    result[4][2,59] -= .09*delta[7]
    result[5][2] += .0684*delta[7]
    result[4][4,61] += .025*delta[8]
    result[4][2,62] += .06*delta[9]
    return result


def run(pool,args):
    out = ROOT/args.run
    out.mkdir(exist_ok=False,parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    weights = t.train.parameters(t.train.gaussian(args.source))
    rows = [r for r in t.fp.cases(t.train.SOURCE/'poses','train',centered=True) if 'estimate' in r]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev='cuda'
    print(torch.cuda.get_device_name(),flush=True)
    mean=torch.zeros(10,device=dev)
    std=torch.ones_like(mean)
    steps=0
    for i in range(args.iters):
        noise = torch.randn((args.population,len(mean)),device=dev)
        params = mean+noise*std
        params[0],params[1] = mean,0
        if i==0:
            params[2:5] = 0.
            params[2:5,4] = torch.tensor([1.,2.,3.],device=dev)
        choices = [adjust(weights,d) for d in params.cpu().numpy()]
        ids = rng.choice(len(rows),size=args.samples,replace=False)
        cases = [(rows[k],t.PROFILES[j%4],True,False) for j,k in enumerate(ids)]
        jobs = [(w,*case) for w in choices for case in cases]
        stats = np.array(pool.map(t.rollout,jobs)).reshape(len(choices),len(cases),-1)
        steps += int(stats[:,:,9].sum())
        # Cross-entropy selection: compare exact task completions first, with
        # the unchanged episode return breaking ties. No change to the reward.
        scores = stats[:,:,6].sum(1)
        returns = stats[:,:,0].mean(1)
        rank = np.lexsort((-returns,-scores))
        elite = params[torch.as_tensor(rank[:args.population//4],device=dev)]
        mean = .3*mean+.7*elite.mean(0)
        std = (.5*std+.5*elite.std(0)).clamp(.2,1.)
        current = adjust(weights,mean.cpu().numpy())
        t.save(out/f'net_{i+1:02d}.pt',current,steps,args.source,method='cross-entropy search')
        with (out/'train.jsonl').open('a') as f:
            print(json.dumps(dict(i=i+1,steps=steps,ids=ids.tolist(),mean=mean.tolist(),std=std.tolist(),
                                  passed=scores.tolist(),returns=returns.tolist(),params=params.tolist())),file=f)
        print(i+1,steps,'mean/base/top',scores[0],scores[1],scores.max(),np.round(mean.cpu().numpy(),2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('--source',type=Path,default=ROOT/'curve5/ppo_000.pt')
    cli.add_argument('--seed',type=int,default=1026)
    cli.add_argument('--iters',type=int,default=10)
    cli.add_argument('--population',type=int,default=20)
    cli.add_argument('--samples',type=int,default=16)
    cli.add_argument('--workers',type=int,default=16)
    args=cli.parse_args()
    if args.population<8 or args.samples<1:
        cli.error('Expected at least eight candidates and one layout')
    torch.set_num_threads(1)
    pool=t.Samplers(args.workers)
    try:
        run(pool,args)
    finally:
        pool.close()
