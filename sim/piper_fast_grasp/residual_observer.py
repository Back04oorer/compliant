"""Learn the previous 10 ms lateral load from arm feedback and the acknowledged MIT target.

This is a simulator observer for free approach, independent of the hardware NEXT model.
"""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from .compliant_eval import BASE
from .mit_ppo import save
from .mit_student import digest
from .run_record import record_run, write_json, write_status


def measurements(q, v, target, current_v):
    return torch.cat((q, v, 20.*(target-q), 15.*(current_v-v)), dim=-1)


def observer():
    return nn.Sequential(nn.Linear(28, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2))


@torch.no_grad()
def sample(world, repeats, validation):
    n = world.n
    total = len(world.bank['seed'])
    start, end = (total-512, total) if validation else (0, total-512)
    records = []
    for _ in range(repeats):
        world.reset(torch.randint(start, end, (n,), device='cuda'))
        angle, strength, onset, duration, choice, begin, span = torch.rand(7, n, device='cuda')
        force = torch.stack((torch.cos(2*math.pi*angle), torch.sin(2*math.pi*angle)), 1)
        force *= (2.+16.*strength[:, None])
        onset = (onset*24).long()
        duration = (duration*34+4).long()
        for t in range(55):
            obs = world.observe()
            active = (t >= onset) & (t < onset+duration)
            applied = force*active[:, None]
            mode = torch.where((t >= begin*30) & (t < begin*30+span*28), (choice*4).long(), 0)
            q = world.q[:, 7:14].clone()
            v = world.v[:, 6:13].clone()
            mask = (world.width > .050) & (world.z < .09) & ~world.invalid
            world.step(obs, mode, applied)
            x = measurements(q, v, world.ctrl[:, :7], world.v[:, 6:13])
            records.append(torch.cat((x, applied, (mask & ~world.invalid)[:, None]), 1))
    data = torch.cat(records)
    if world.overflow.numpy()[0] or not torch.isfinite(data).all():
        raise RuntimeError('Invalid observer samples')
    data = data[data[:, -1] > 0]
    return data[:, :28].contiguous(), data[:, 28:30].contiguous()


def train(cfg, out):
    from .compliant_gpu import Worlds
    torch.manual_seed(cfg['seed'])
    world = Worlds(cfg['envs'], BASE, Path(cfg['bank']))
    if len(world.bank['seed']) <= 512:
        raise ValueError('Insufficient bank size')
    x, y = sample(world, 7, False)
    vx, vy = sample(world, 1, True)
    model = observer().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    best = math.inf
    print('Training samples', len(x), 'validation', len(vx), flush=True)
    for epoch in range(1, cfg['epochs']+1):
        opt.param_groups[0]['lr'] = .0001+.0019*.5*(1+math.cos(math.pi*epoch/cfg['epochs']))
        for idx in torch.randperm(len(x), device='cuda').split(4096):
            error = model(x[idx])-y[idx]/10.
            loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.08)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            errors = (model(vx)*10.-vy).norm(dim=1)
            rmse = float(errors.square().mean().sqrt())
            p99 = float(errors[vy.norm(dim=1) == 0].quantile(.99))
            if rmse < best:
                best = rmse
                save(out/'observer.pt', dict(model=model.state_dict(), base=cfg['base_sha256'],
                                              epoch=epoch, rmse_n=rmse, unforced_p99_n=p99))
            print(epoch, 'RMSE (N)', round(rmse, 3), 'clean p99 (N)', round(p99, 3), flush=True)
            write_status(out, 'trained' if epoch == cfg['epochs'] else 'training',
                         epoch*len(x), epoch=epoch, best_rmse_n=best)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bank', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--envs', type=int, default=4096)
    cli.add_argument('--seed', type=int, default=121511)
    cli.add_argument('--epochs', type=int, default=40)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = dict(seed=args.seed, epochs=args.epochs, envs=args.envs, bank=str(args.bank),
               base_sha256=digest(BASE), bank_sha256=digest(args.bank), code=digest(Path(__file__)))
    with record_run(args.output, cfg, BASE):
        write_json(args.output/'config.json', cfg)
        train(cfg, args.output)
