"""Offline causal XYZ estimator for the Legion sample stream. No policy updates."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .legion_data import ACK, Q, T, U, V, digest, records

HISTORY = 12
V7 = Path('outputs/pose_student/compliant_duration_07/train/soft_012.pt')
V7_DIGEST = 'dbc7c9fb1dad92b4659cd9286c6a4f248d7a080c45e0afd339516e32270ad29c'


def features(a):
    """Batch by time. The current target and its ACK are not yet available."""
    first = a[:,0:1]
    prev = torch.cat((first,a[:,:-1]),1)
    prev2 = torch.cat((prev[:,0:1],prev[:,:-1]),1)
    pos, vel = a[:,:,Q], a[:,:,V]
    dt = (a[:,:,T]-prev[:,:,T])[:,:,None]
    lag = (prev[:,:,ACK]-prev[:,:,T])[:,:,None]
    last = prev[:,:,U]-pos
    diff = prev[:,:,U]-prev2[:,:,U]
    # Avoid using any current command even on the first observation.
    lag[:,0] = 0.
    last[:,0] = 0.
    diff[:,:2] = 0.
    if a.shape[-1]==37:
        # The error state is measured motion minus the autonomous no-push
        # predictor. No current force, contact state or paired rollout enters here.
        dq,dv = a[:,:,23:30],a[:,:,30:37]
        return torch.cat((pos,vel*.4,4*last,100*dq,5*dv,
                          180*(dq-prev[:,:,23:30]),100*dt,100*lag),-1).clamp(-8,8)
    # Fixed scale features in radians and seconds, no fitted stats from validation or test.
    return torch.cat((pos,vel,8*last,16*diff,8*(vel-prev[:,:,V]),
                      140*(pos-prev[:,:,Q]-vel*dt),100*dt,100*lag),-1).clamp(-6,6)


def windows(a, history=HISTORY):
    x = features(a)
    # Sampling at t uses t and the preceding history only.
    return x.unfold(1,history,1).transpose(-1,-2).flatten(-2)


def model(history=HISTORY):
    return nn.Sequential(nn.Linear(history*44,384), nn.SiLU(),
                         nn.Linear(384,256), nn.SiLU(), nn.Linear(256,192), nn.SiLU(),
                         nn.Linear(192,128), nn.SiLU(), nn.Linear(128,4))


def pack(data, history):
    a = data['raw']
    mask = data['valid'][:,history-1:].clone()
    good = (a[:,:,T].diff(dim=1)>0)&(a[:,:,T].diff(dim=1)<=.025)
    mask &= good.unfold(1,history-1,1).all(2)
    x = windows(a,history)[mask]
    y = data['force'][:,history-1:][mask]
    return x, y


def batches(path, part, h, sim_only=False, reference=True):
    for f in sorted(path.glob(part+'_*.pt')):
        d = torch.load(f,map_location='cuda',weights_only=True)
        if sim_only:
            subset = d['source']>=.36
            d = {k:v[subset] for k,v in d.items()}
        if not reference:
            d['raw'] = d['raw'][:,:,:23]
        yield pack(d,h)


def real_windows(root,part,h,include_next=True,reference=True):
    def group(seq):
        data = torch.as_tensor(seq[None,:,:37 if reference else 23],dtype=torch.float32)
        return pack(dict(raw=data,valid=torch.ones(data.shape[:2],dtype=torch.bool),
                         force=data.new_zeros((*data.shape[:2],3))),h)[0]
    with np.load(root/f'ref_{part}.npz') as src:
        actual = torch.cat([group(src[k]) for k in records(root,part)])
        if not include_next:
            return actual
        motion = torch.cat([group(src[k]) for k in src.files if '_ep_' in k and len(src[k])>=h])
    return actual,motion


def predict(net,x):
    result = torch.cat([net(a) for a in x.split(16384)])
    return result[:,:3].float()*10, result[:,3].float().sigmoid()


def gate(raw,prob,threshold):
    return torch.where((prob>=threshold)[...,None],raw,0.)


def augment(x,y,h,noise,scale):
    # Do not let a force predictor learn a particular session's residual as a
    # fingerprint. Randomize sign, clock jitter and correlated model errors.
    n = len(x)
    r = torch.rand(n,1,6,device=x.device)
    z = x.view(n,h,44)
    sign = torch.where(r[:,:,0]>.5,1.,-1.)
    y = y*sign
    z[:,:,21:42] *= sign[:,:,None]
    if noise is not None:
        draw = noise[torch.randint(len(noise),(n,),device=x.device)]
        z[:,:,21:42] += draw*(2*r[:,:,:1].roll(1,0)-1)*scale
    fixed = torch.randn(n,1,44,device=x.device)
    z[:,:,:7] += fixed[:,:,:7]*.05
    z[:,:,7:21] += fixed[:,:,7:21]*.08
    z[:,:,21:28] += fixed[:,:,21:28]*(.13*scale)
    z[:,:,28:35] += fixed[:,:,28:35]*(.065*scale)
    z[:,:,42:] += fixed[:,:,42:]*.16
    z += torch.randn_like(z)*(.085*scale)*r[:,:,1:2]
    return x,y


def fit(args):
    torch.manual_seed(args.seed)
    if digest(V7) != V7_DIGEST:
        raise ValueError('Unexpected original PPO')
    torch.set_float32_matmul_precision('high')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    h = args.history
    cfg = dict(args=vars(args).copy(), actor_sha256=digest(V7), code=digest(Path(__file__)),
               simulation=digest(args.pairs/'settings.json'), records=digest(args.root/'records.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=2,default=str)+'\n')
    twin = not args.raw
    data = list(batches(args.pairs,'train',h,args.sim_only,twin))
    actual,extra = real_windows(args.root,'train',h,reference=twin)
    noise = None
    # Weak "no intentional push" labels only on recorded free motion, never after contact.
    if not args.sim_only:
        if args.augment:
            noise = torch.cat((extra,actual.repeat(80,1))).cuda().view(-1,h,44)[:,:,21:42].clamp(-1.5,1.5)
        for obs,repeats in [(actual,300),(extra,2)]:
            data.append((obs.cuda().repeat(repeats,1),torch.zeros(len(obs)*repeats,3,device='cuda')))
    x,y = (torch.cat(items) for items in zip(*data))
    del data
    vx,vy = next(batches(args.pairs,'valid',h,reference=twin))
    rx = real_windows(args.root,'valid',h,False,twin).cuda()
    net = model(h).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002, fused=True)
    print('train',len(x),'valid',len(vx),'topcam',len(actual),'next',len(extra),
          torch.cuda.get_device_name(), 'GB',round(torch.cuda.memory_allocated()/1e9,2), flush=True)
    best, logs = math.inf, []
    for epoch in range(1,args.epochs+1):
        ts = perf_counter()
        net.train()
        opt.param_groups[0]['lr'] = .00006+.00165*.5*(1+math.cos(math.pi*(epoch-1)/args.epochs))
        for batch in torch.randperm(len(x),device='cuda').split(args.batch):
            inp, ref = x[batch],y[batch]
            if args.augment:
                inp,ref = augment(inp,ref,h,noise,args.augment)
            mag = ref.norm(dim=1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = net(inp)
            err = F.smooth_l1_loss(pred[:,:3].float(),ref*.1,beta=.075,reduction='none').sum(1)
            weight = 1./(1.+mag/5.)
            label = (mag>.05).float()
            score = F.binary_cross_entropy_with_logits(pred[:,3].float(),label,reduction='none')
            loss = (weight*err+.12*score).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            est,prob = predict(net,vx)
            rv,rp = predict(net,rx)
            mag = vy.norm(dim=1)
            # Choose a confidence cut from the validation split only.
            quiet = mag<.01
            threshold = max(.55, min(.97, float(torch.quantile(prob[quiet],.975))))
            pred = gate(est,prob,threshold)
            diff = (pred-vy).norm(dim=1)
            rmse = float(diff.square().mean().sqrt())
            fp = int((rp>=threshold).sum())
            small = (mag>1.9)&(mag<2.1)
            recall2 = float((prob[small]>=threshold).float().mean())
            metric = rmse+.7*(1.-recall2)+.1*min(fp,5)
            stat = dict(epoch=epoch,threshold=round(threshold,6),rmse=round(rmse,4),
                        recall2=round(recall2,4),real_active_frames=fp,real_valid=len(rx),
                        sim_quiet_p99=round(float(est[quiet].norm(dim=1).quantile(.99)),3),
                        objective=round(metric,4),seconds=round(perf_counter()-ts,2))
            if metric<best:
                best = metric
                torch.save(dict(model=net.state_dict(),history=h,threshold=threshold,reference=twin,
                                epoch=epoch, actor_sha256=V7_DIGEST, valid=stat),out/'observer.pt')
            logs.append(stat)
            print(json.dumps(stat),flush=True)
            (out/'learning.json').write_text(json.dumps(logs,indent=2)+'\n')
    assert digest(V7) == V7_DIGEST


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ['root','pairs','out']:
        cli.add_argument(name,type=Path)
    cli.add_argument('--epochs',type=int,default=42)
    cli.add_argument('--seed',type=int,default=121583)
    cli.add_argument('--history',type=int,default=HISTORY)
    cli.add_argument('--batch',type=int,default=8192)
    cli.add_argument('--sim-only',action='store_true')
    cli.add_argument('--augment',type=float,default=0.)
    cli.add_argument('--raw',action='store_true')
    fit(cli.parse_args())
