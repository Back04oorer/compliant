"""Learn the previous 10 ms wrist load from arm feedback and the acknowledged MIT target.

This is a simulator observer for free approach, independent of the hardware NEXT model.
"""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from .compliant_eval import BASE
from .compliant_policy import alternative
from .mit_ppo import save
from .mit_student import digest
from .residual_policy import spatial_force
from .run_record import record_run, write_json, write_status


def measurements(q, v, target, current_v, predicted_v=None):
    velocity = 15.*(current_v-v) if predicted_v is None else 40.*(current_v-predicted_v)
    return torch.cat((q, v, 20.*(target-q), velocity), dim=-1)


class WristLoad(nn.Module):
    """Map joint velocity prediction errors to XYZ with a state-dependent matrix."""
    def __init__(self):
        super().__init__()
        self.matrix = nn.Sequential(nn.Linear(28, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                                    nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 21))

    def forward(self, x):
        # Exact zero velocity innovation must produce zero estimated external load.
        return (self.matrix(x).unflatten(-1, (3, 7))*x[..., None, -7:]).sum(-1)


def observer(axes=2, *, wide=False):
    if wide:
        if axes != 3:
            raise ValueError('Wide force range requires XYZ')
        return WristLoad()
    return nn.Sequential(nn.Linear(28, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, axes))


@torch.no_grad()
def sample(world, repeats, validation, axes=2, transit=False, touch=False, wide=False):
    n = world.n
    total = len(world.bank['seed'])
    start, end = (total-512, total) if validation else (0, total-512)
    records = []
    for _ in range(repeats):
        world.reset(torch.randint(start, end, (n,), device='cuda'))
        if wide:
            world.vary_prediction(validation)
        angle, strength, onset, duration, choice, begin, span = torch.rand(7, n, device='cuda')
        force = torch.stack((torch.cos(2*math.pi*angle), torch.sin(2*math.pi*angle)), 1)
        magnitude = 2.+16.*strength
        if wide:
            magnitude = torch.where(strength < .4, .1+4.75*strength, 2.+30.*(strength-.4))
        elif touch:
            magnitude = torch.where(strength < .8, .35+5.8125*strength, 5.+65.*(strength-.8))
        force *= magnitude[:, None]
        if axes == 3:
            force = spatial_force(force, *torch.rand(2, n, device='cuda'))
        onset = (onset*24).long()
        duration = (duration*34+4).long()
        for t in range(55):
            obs = world.observe()
            active = (t >= onset) & (t < onset+duration)
            applied = force*active[:, None]
            mode = torch.where((t >= begin*30) & (t < begin*30+span*28), (choice*4).long(), 0)
            q = world.q[:, 7:14].clone()
            v = world.v[:, 6:13].clone()
            if transit:
                mask = (world.width > .046) & (world.z > .021) & ~world.invalid
                raw, tilt = world.prior(obs)
                held = alternative(obs, mode)
                # Include braking and pausing in free space, away from the block.
                held[:, :3] = torch.where((world.z > .080)[:, None],
                                          -.6*obs[:, 3:6]*.0025, held[:, :3])
                world.advance(torch.where((mode == 0)[:, None], raw, held), tilt, applied)
            else:
                mask = (world.width > .050) & (world.z < .09) & ~world.invalid
                world.step(obs, mode, applied)
            target = world.ctrl[:, :7]
            predicted = world.unloaded_velocity(q, v, world.width, target) if touch else None
            x = measurements(q, v, target, world.v[:, 6:13], predicted)
            records.append(torch.cat((x, applied, (mask & ~world.invalid)[:, None]), 1))
    data = torch.cat(records)
    if world.overflow.numpy()[0] or not torch.isfinite(data).all():
        raise RuntimeError('Invalid observer samples')
    data = data[data[:, -1] > 0]
    return data[:, :28].contiguous(), data[:, 28:28+axes].contiguous()


def train(cfg, out):
    from .compliant_gpu import Worlds
    torch.manual_seed(cfg['seed'])
    world = Worlds(cfg['envs'], BASE, Path(cfg['bank']))
    if len(world.bank['seed']) <= 512:
        raise ValueError('Insufficient bank size')
    axes = cfg['axes']
    transit = cfg['transit']
    if transit and (axes != 3 or 'crossing' not in world.bank):
        raise ValueError('Full approach needs --xyz and an approach bank')
    touch = cfg.get('touch', False)
    wide = cfg.get('wide', False)
    if touch:
        world.enable_prediction(vary_inertia=wide)
    x, y = sample(world, 10 if transit else 7, False, axes, transit, touch, wide)
    vx, vy = sample(world, 1, True, axes, transit, touch, wide)
    model = observer(axes, wide=wide).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    best = math.inf
    print('Training samples', len(x), 'validation', len(vx), flush=True)
    for epoch in range(1, cfg['epochs']+1):
        opt.param_groups[0]['lr'] = .0001+.0019*.5*(1+math.cos(math.pi*epoch/cfg['epochs']))
        for idx in torch.randperm(len(x), device='cuda').split(4096):
            error = model(x[idx])-y[idx]/10.
            if wide:
                # Retain gradients on weak inputs even with 20 N outliers in the batch.
                scale = 1./(1.+y[idx].norm(dim=1)/2.)
                loss = (scale*torch.nn.functional.smooth_l1_loss(
                    error, torch.zeros_like(error), beta=.025, reduction='none').mean(1)).mean()
            else:
                loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.08)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            delta = model(vx)*10.-vy
            errors = delta.norm(dim=1)
            rmse = float(errors.square().mean().sqrt())
            p99 = float(errors[vy.norm(dim=1) == 0].quantile(.99))
            if rmse < best:
                best = rmse
                save(out/'observer.pt', dict(model=model.state_dict(), base=cfg['base_sha256'], axes=axes,
                                              transit=transit, touch=touch, wide=wide,
                                              axis_rmse_n=delta.square().mean(0).sqrt().tolist(),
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
    cli.add_argument('--xyz', action='store_true')
    cli.add_argument('--transit', action='store_true')
    cli.add_argument('--touch', action='store_true', help='Learn light pushes from unloaded prediction errors')
    cli.add_argument('--wide', action='store_true', help='Cover 0–20 N and vary observer inertia')
    args = cli.parse_args()
    if args.wide and not args.touch:
        cli.error('--wide requires --touch')
    if args.touch and not (args.transit and args.xyz):
        cli.error('--touch requires --transit --xyz')
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = dict(seed=args.seed, epochs=args.epochs, envs=args.envs, bank=str(args.bank), axes=3 if args.xyz else 2,
               transit=args.transit, touch=args.touch, wide=args.wide,
               base_sha256=digest(BASE), bank_sha256=digest(args.bank), code=digest(Path(__file__)))
    with record_run(args.output, cfg, BASE):
        write_json(args.output/'config.json', cfg)
        train(cfg, args.output)
