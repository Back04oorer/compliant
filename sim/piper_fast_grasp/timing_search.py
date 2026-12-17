"""Train a Student in-place in the original 12-64-64-5 layer sizes.
Distill the old model into the less redundant units, then explore response
curvature using the remaining units. Only the existing MLP is serialized.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from . import timing_ppo as t
from .timing_fit import ROOT


def reduce(layer, bias, head, last, x, n):
    # Greedy leave-one-channel-out projection on the visitation distribution.
    h = torch.tanh(x @ layer.T + bias)
    h = torch.cat([h,torch.ones_like(h[:,:1])],1)
    out = torch.cat([head,last[:,None]],1)
    while layer.shape[0] > n:
        gram = h.T@h + .001*torch.eye(h.shape[1],device=x.device,dtype=x.dtype)
        inv = torch.linalg.inv(gram)
        cost = out.square().sum(0) / inv.diagonal()
        j = int(cost[:-1].argmin())
        keep = torch.arange(h.shape[1],device=x.device)!=j
        coeff = -inv[keep,j]/inv[j,j]
        out = out[:,keep]+out[:,j,None]*coeff
        layer,bias,h = layer[keep[:-1]],bias[keep[:-1]],h[:,keep]
    return layer,bias,out[:,:-1],out[:,-1]


def initialize_model(obs,source,device):
    actor = t.train.gaussian(source).to(device).requires_grad_(False)
    x = torch.as_tensor(obs,dtype=torch.float32,device=device)
    # Avoid losing coverage of states outside a single narrow closing path.
    x = torch.cat([x,x+torch.randn_like(x)*.06,x+torch.randn_like(x)*.16])
    y = actor(x)
    n=59
    w,b,v,c,h,d = (a.double() for a in actor.parameters())
    w,b,v,c = reduce(w,b,v,c,x.double(),n)
    v,c,h,d = reduce(v,c,h,d,torch.tanh(x.double()@w.T+b),n)
    small = nn.Sequential(nn.Linear(12,n),nn.Tanh(),nn.Linear(n,n),nn.Tanh(),nn.Linear(n,5)).to(device)
    with torch.no_grad():
        for dst,src in zip(small.parameters(),[w,b,v,c,h,d]):
            dst.copy_(src)
    opt = torch.optim.Adam(small.parameters(),lr=.00035)
    for epoch in range(100):
        opt.param_groups[0]['lr']=.00035*(1.-epoch/100)
        for idx in torch.randperm(len(x),device=device).split(4096):
            loss = (small(x[idx])-y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print('Warm-start RMSE',((small(x)-y).square().mean(0)**.5).detach().cpu().numpy(),flush=True)
    w,b,v,c,h,d=t.train.parameters(small)
    result=[np.zeros_like(u) for u in t.train.parameters(actor)]
    result[0][:n],result[1][:n]=w,b
    result[2][:n,:n],result[3][:n]=v,c
    result[4][:,:n],result[5][:]=h,d
    # Initialize spare channels at different scales of the existing features.
    # All their outgoing weights start at zero. No fixed offsets on any action.
    for j,(col,scale,center) in enumerate(((7,5.,0.),(7,2.,.3),(2,2.5,.35),(5,1.,0.),(8,1.5,.4)),n):
        result[0][j,col] = scale
        result[1][j] = -center*scale
        result[2][j,j] = 1.
    return result


def warm(pool,args):
    out = ROOT/args.run
    out.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(args.seed)
    print(torch.cuda.get_device_name(),flush=True)
    rows = [r for r in t.fp.cases(t.train.SOURCE/'poses','train',centered=True) if 'estimate' in r]
    weights = [t.train.parameters(t.train.gaussian(path))
               for path in [args.source,t.train.BASE,args.explorer]]
    obs = np.concatenate(pool.map(t.rollout,[(weights[i%3],r,t.PROFILES[i%4],i%8<4,True)
                                            for i,r in enumerate(rows[:192])]))
    initial = initialize_model(obs,args.source,'cuda')
    t.save(out/'init.pt',initial,0,args.source,method='distillation')
    np.save(out/'basis.npy',t.directions(initial,obs,'cuda'))
    (out/'config.json').write_text(json.dumps(dict(vars(args),samples=len(obs)),default=str))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('--source',type=Path,default=t.PREVIOUS)
    cli.add_argument('--explorer',type=Path,default=ROOT/'z1/ppo_020.pt')
    cli.add_argument('--seed',type=int,default=1023)
    cli.add_argument('--workers',type=int,default=12)
    args=cli.parse_args()
    torch.set_num_threads(1)
    pool=t.Samplers(args.workers)
    try:
        warm(pool,args)
    finally:
        pool.close()
