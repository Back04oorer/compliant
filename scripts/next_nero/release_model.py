"""Causal, offline 100 Hz load classification. No robot interfaces."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .release_data import OUT, CAL_OUT


def features(q, tau, cmd, *, zero=None):
    """[batch, time, joint]. First sample is the stationary reference."""
    def velocity(n):
        past = torch.cat((q[:, :1].expand(-1,n,-1),q),1)[:, :q.size(1)]
        return (q-past)*(100/n)

    if zero is None:
        neutral, torque = cmd[:,None], tau[:,:1]
    else:
        neutral, torque = zero
    v2, v10, v30 = (velocity(n) for n in (2,10,30))
    vectors = (cmd[:, None].expand_as(q), torch.asinh((q-neutral)*200),
               torch.asinh(v2*100), torch.asinh(v10*200), torch.asinh(v30*200),
               torch.asinh((v2-v10)*200), torch.asinh((v10-v30)*200),
               torch.asinh((tau-torque)*3))
    return torch.cat(vectors, -1)


class ReleaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(56,384), nn.LayerNorm(384), nn.SiLU(),
                                   nn.Linear(384,512), nn.LayerNorm(512))
        self.gru = nn.GRU(512,512,4,batch_first=True,dropout=.08)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512,256), nn.SiLU(), nn.Linear(256,2))

    def forward(self, x, hidden=None):
        h, hidden = self.gru(self.embed(x), hidden)
        return self.head(h), hidden


def dataset(files, device, *, calibrated=False):
    parts = []
    for path in files:
        with np.load(path) as f:
            q, tau, cmd, load = (torch.from_numpy(f[k]).to(device) for k in ('q','tau','cmd','load'))
            if calibrated:
                # Only the verified no-contact prefix is available for calibration.
                if torch.any(load[:,:50] != 0):
                    raise ValueError('Loaded calibration interval')
                zero = tuple(z[:,:50].quantile(.5,dim=1,keepdim=True) for z in (q,tau))
                parts.append((features(q[:,50:],tau[:,50:],cmd,zero=zero),load[:,50:]))
            else:
                parts.append((features(q,tau,cmd),load))
    return tuple(torch.cat(items,0) for items in zip(*parts))


def criterion(pred, force):
    logits, estimate = pred.float().unbind(-1)
    cls = F.binary_cross_entropy_with_logits(logits,(force>0).float(),reduction='none')
    reg = F.smooth_l1_loss(estimate,torch.log1p(force),beta=.4,reduction='none')
    return ((cls+.25*reg)*(1+.6*((force>0)&(force<3)))).mean()


def metrics(pred, y):
    logit, reg = pred.float().unbind(-1)
    p = torch.sigmoid(logit)
    return dict(loss=criterion(pred,y).item(),
                missed_load_pct=100*(p[y>0]<.5).float().mean().item(),
                false_load_pct=100*(p[y==0]>=.5).float().mean().item(),
                missed_1n_pct=100*(p[y>=1]<.5).float().mean().item(),
                force_mae=(reg.expm1().clamp_min(0)-y).abs().mean().item())


def train(args):
    torch.manual_seed(731)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    files = sorted((OUT/'data').glob('*.npz'))
    assert len(files)==24
    dest = CAL_OUT if args.calibrated else OUT
    train_files, val_files = files[2:], files[:2]
    if args.calibrated:
        more = sorted((dest/'data').glob('*.npz'))
        assert len(more)==24
        train_files += more[2:]
        val_files += more[:2]
    x,y = dataset(train_files,'cuda',calibrated=args.calibrated)
    vx,vy = dataset(val_files,'cuda',calibrated=args.calibrated)
    model = ReleaseNet().cuda()
    if args.calibrated:
        model.load_state_dict(torch.load(OUT/'best.pt',weights_only=True,map_location='cpu')['model'])
    count = sum(p.numel() for p in model.parameters())
    print('model',count,'train',x.shape,'val',vx.shape,flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01,fused=True)
    batches = len(x)//args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt,.00015 if args.calibrated else .0006,epochs=args.epochs,
                                                    steps_per_epoch=batches,pct_start=.09)
    best = float('inf')
    start = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for indices in torch.randperm(len(x),device='cuda')[:batches*args.batch].split(args.batch):
            # Random sub-sequences prevent using the absolute simulation time as a label.
            offsets = torch.randint(0, x.size(1)-args.window+1,(len(indices),1),device='cuda')
            times = offsets+torch.arange(args.window,device='cuda')
            batch = x[indices[:,None],times]
            truth = y[indices[:,None],times]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred,_ = model(batch)
                loss = criterion(pred[:,24:],truth[:,24:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            scheduler.step()
            losses.append(loss.detach())
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            pred = torch.cat([model(b)[0] for b in vx.split(64)])
            row = metrics(pred[:,40:],vy[:,40:])
        row.update(epoch=epoch+1,train=torch.stack(losses).mean().item(),
                   seconds=round(time.monotonic()-start,2))
        print(json.dumps(row),flush=True)
        with (dest/'history.jsonl').open('a') as fp:
            fp.write(json.dumps(row)+'\n')
        if row['loss'] < best:
            best = row['loss']
            torch.save(dict(model=model.state_dict(),val=row,params=count,args=vars(args)),dest/'saving.tmp')
            (dest/'saving.tmp').replace(dest/'best.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--window',type=int,default=224)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--calibrated',action='store_true')
    train(parser.parse_args())
