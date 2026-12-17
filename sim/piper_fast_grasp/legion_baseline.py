"""Re-evaluate the frozen V7 10 ms estimator on the exact same synthetic sensor stream."""
from pathlib import Path
import argparse

import torch

from .compliant_eval import BASE
from .compliant_gpu import Worlds
from .legion_data import Q, V, T, U, digest
from .legion_observer import V7, V7_DIGEST
from .legion_sim import BANK
from .residual_observer import measurements, observer


@torch.no_grad()
def run(path):
    if digest(V7)!=V7_DIGEST:
        raise ValueError(V7)
    world = Worlds(4096,BASE,BANK)
    world.enable_prediction()
    net = observer(3,wide=True).cuda().eval()
    net.load_state_dict(torch.load(V7,weights_only=True,map_location='cuda')['observer'])
    for part in ['valid','test']:
        d = torch.load(path/f'{part}_00.pt',map_location='cuda',weights_only=True)
        raw = d['raw']
        prior = raw[:,:-1].reshape(-1,raw.shape[-1])
        now = raw[:,1:].reshape(-1,raw.shape[-1])
        result = torch.zeros(len(prior),3,device='cuda')
        for start in range(0,len(prior),world.n):
            idx = torch.arange(start,start+world.n,device='cuda').clamp_max(len(prior)-1)
            a,b = prior[idx],now[idx]
            q,v,target = a[:,Q],a[:,V],a[:,U]
            pred = world.unloaded_velocity(q,v,q.new_full((world.n,),.076),target)
            estimate = net(measurements(q,v,target,b[:,V],pred))*10.
            result[idx] = estimate
        est = torch.zeros_like(d['force'])
        est[:,1:] = result.reshape(raw.shape[0],-1,3)
        if not torch.isfinite(est).all():
            raise ValueError('Non-finite estimates')
        torch.save(est.cpu(),path/f'legacy_{part}.pt')
        print(part,est.shape,float((abs(raw[:,:,T].diff(dim=1)-.01)<.001).float().mean()),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path',type=Path)
    run(cli.parse_args().path)
