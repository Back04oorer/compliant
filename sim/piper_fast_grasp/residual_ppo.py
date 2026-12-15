"""Train paired Gaussian PPO residuals under forces and moving compliant contacts."""
import argparse
import json
import math
import os
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from .compliant_eval import BASE
from .compliant_gpu import Worlds
from .compliant_ppo import schedule, spring_loss
from .mit_ppo import save
from .mit_student import digest
from .residual_observer import measurements, observer
from .residual_policy import OUTPUTS, PERIOD, VERSION, WINDOW, Response, integrate, network
from .run_record import record_run, write_json, write_status

WEIGHTS = {'task': 0., 'soft': .65, 'strong': 1.5}
STD = .38


class Learner:
    def __init__(self):
        self.actor = network().cuda()
        self.critic = network(1).cuda()
        nn.init.orthogonal_(self.actor[-1].weight, .02)
        nn.init.zeros_(self.actor[-1].bias)
        self.opt = torch.optim.Adam([dict(params=self.actor.parameters(), lr=.00055),
                                     dict(params=self.critic.parameters(), lr=.002)], eps=1e-5, fused=True)

    def update(self, batch):
        obs, action, old_mean, active, returns = batch
        x, a, old, target = (u[active] for u in (obs, action, old_mean, returns))
        if len(x) < 2:
            raise RuntimeError('No usable interventions')
        with torch.no_grad():
            adv = target-self.critic(x).squeeze(-1)
            adv = (adv-adv.mean())/(adv.std()+1.e-6)
        for _ in range(5):
            for idx in torch.randperm(len(x), device='cuda').split(2048):
                # The shared tanh transform cancels in the likelihood ratio.
                change = (a[idx]-old[idx]).square()-(a[idx]-self.actor(x[idx])).square()
                ratio = (change.sum(1)/ (2.*STD**2)).exp()
                surrogate = torch.minimum(ratio*adv[idx], ratio.clamp(.8, 1.2)*adv[idx])
                value = self.critic(x[idx]).squeeze(-1)
                loss = -surrogate.mean()+.25*(value-target[idx]).square().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for net in (self.actor, self.critic):
                    nn.utils.clip_grad_norm_(net.parameters(), 1.)
                self.opt.step()
            with torch.no_grad():
                kl = float((old-self.actor(x)).square().sum(1).mean()/(2.*STD**2))
                if not math.isfinite(kl):
                    raise RuntimeError('Nonfinite PPO update')
                if kl > .025:
                    break
        return dict(kl=round(kl, 5), actions=len(x))


@torch.no_grad()
def rollout(world, estimator, agents, horizon, validation=False):
    w = world
    copies = len(agents)
    n = w.n//copies
    ids, drive, onset, span = schedule(n, copies, len(w.bank['seed']), validation)
    w.reset(ids)
    gen = torch.Generator(device='cuda').manual_seed(19381) if validation else None
    u, v = torch.rand(2, n, generator=gen, device='cuda')
    stiffness = (300.+350.*u).repeat(copies)
    environment = torch.where(v < .3, 150.+v*1300., 0.).repeat(copies)
    response = Response(stiffness)
    weights = drive.new_tensor(list(WEIGHTS.values())).repeat_interleave(n)
    pushed = drive.norm(dim=1) > 0
    reference = torch.zeros_like(drive)
    speed = torch.zeros_like(drive)
    estimate = torch.zeros_like(drive)
    zero = torch.zeros_like(stiffness)
    intervened = torch.zeros_like(pushed)
    penalty = ticks = zero
    steady = best = torch.zeros_like(ids)
    low = high = w.q[:, :3].clone()
    steps = []
    for t in range(horizon):
        x = w.observe()
        raw, tilt = w.prior(x)
        applied = torch.zeros_like(drive)
        if t < WINDOW:
            obs = response.observe(x, estimate)
            if t % PERIOD == 0:
                mean = torch.cat([p.actor(b) for p, b in zip(agents, obs.split(n))])
                noise = torch.randn(n, OUTPUTS, device='cuda').repeat(copies, 1) if not validation else 0.
                sample = mean+STD*noise
                steps.append([obs, sample, mean, torch.zeros_like(pushed), zero])
            before = response.action
            action, tilt = response.correct(x, raw, tilt, sample)
            active = response.mix > 0
            steps[-1][3] |= active & ~w.invalid
            intervened |= active
            q = w.q[:, 7:14].clone()
            velocity = w.v[:, 6:13].clone()
            pulse = pushed & (onset <= t) & (t < onset+span)
            if t < w.reference.shape[1]-1:
                # A fraction of pushes come from a moving spring. Motion along the
                # drive relieves the contact, with no tensile force on separation.
                direction = drive/drive.norm(dim=1, keepdim=True).clamp_min(1.)
                retreat = ((w.tip[:, :2]-w.reference[:, t])*direction).sum(1)
                resistance = torch.where(t < w.length, environment*retreat, 0.)
                force = (drive.norm(dim=1)-resistance).clamp(0., 18.)
                applied = direction*(force*pulse)[:, None]
        else:
            action = raw
        w.advance(action, tilt, applied)
        if t < WINDOW:
            estimate = 10.*estimator(measurements(q, velocity, w.ctrl[:, :7], w.v[:, 6:13]))
            # Force labels are privileged training data and never actor inputs.
            reference, speed = integrate(reference, speed, applied, stiffness)
            cost = .025*(response.action-before).square().sum(1)+.003*response.action.square().sum(1)
            if t < w.reference.shape[1]-1:
                valid = pulse & (t+1 < w.length)
                compliance = spring_loss(w.tip[:, :2], w.reference[:, t+1], reference)
                cost = cost+weights*compliance*valid
                penalty = penalty+compliance*valid
                ticks = ticks+valid
            since = t-onset-span
            recovering = pushed & (since >= 6) & (since < 32)
            align = ((w.tip[:, :2]-w.xy)/.012).square().sum(1)
            cost = cost+.14*recovering*(1.-torch.exp(-.5*align))+.3*(~pushed & active)
            steps[-1][4] = steps[-1][4]-cost
        pos = w.q[:, :3]
        low, high = torch.minimum(low, pos), torch.maximum(high, pos)
        reset = (steady == 0) | ((high-low).norm(dim=1) > .003)
        low = torch.where(reset[:, None], pos, low)
        high = torch.where(reset[:, None], pos, high)
        grasp = (w.s[:, 2] >= 10) & (pos[:, 2] >= w.z0+.2)
        steady = torch.where(grasp, torch.where(reset, 1, steady+1), 0)
        best = torch.maximum(best, steady)
    if w.overflow.numpy()[0] or not torch.isfinite(w.q).all() or not torch.isfinite(penalty).all():
        raise RuntimeError('Invalid physics or contact overflow')
    win = (best >= 101) & ~w.invalid
    score = (1.*(w.s[:, 3] > 0)+3.*(w.height/.2).clamp(0., 1.)+
             2.*(best/101.).clamp(0., 1.)+5.*win)
    future = torch.where(w.invalid, -2., score)
    fields = [torch.stack(u) for u in zip(*steps, strict=True)]
    rewards = fields[-1]
    for t in reversed(range(len(rewards))):
        future = rewards[t]+future
        rewards[t] = future
    metrics = torch.stack((win & ~pushed, ~pushed, win & pushed, pushed, intervened & ~pushed,
                           intervened & pushed, penalty, ticks, w.invalid, future), 1)
    results = []
    for j, group in enumerate(metrics.split(n)):
        c, nc, s, ns, false, hit, cost, count, invalid, ret = group.sum(0).tolist()
        stats = dict(clean=c/max(nc, 1), pushed=s/max(ns, 1), false=false/max(nc, 1),
                     hit=hit/max(ns, 1), spring=cost/max(count, 1), bad=invalid/n, reward=ret/n)
        results.append(([u[:, j*n:(j+1)*n] for u in fields], {k: round(v, 5) for k, v in stats.items()}))
    return results


def train(args, cfg):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    w = Worlds(args.envs*len(WEIGHTS), BASE, args.bank)
    if len(w.bank['seed']) <= 512:
        raise ValueError('Reserve 512 layouts for validation')
    saved = torch.load(args.observer, map_location='cpu', weights_only=True)
    if saved['base'] != cfg['base_sha256']:
        raise ValueError('Observer mismatch')
    model = observer().cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model'])
    learners = [Learner() for _ in WEIGHTS]
    for p in learners[1:]:
        p.actor.load_state_dict(learners[0].actor.state_dict())
        p.critic.load_state_dict(learners[0].critic.state_dict())
    start = monotonic()
    for it in range(1, args.iterations+1):
        steps = it*w.n*args.horizon
        row = dict(iteration=it, steps=steps)
        data = rollout(w, model, learners, args.horizon)
        for name, agent, (batch, stats) in zip(WEIGHTS, learners, data, strict=True):
            row[name] = dict(**stats, **agent.update(batch))
        check = it == 1 or it == args.iterations or it % args.eval_every == 0
        if check:
            val = rollout(w, model, learners, args.horizon, validation=True)
            for name, agent, (_, stats) in zip(WEIGHTS, learners, val, strict=True):
                row[name]['validation'] = stats
                payload = dict(version=VERSION, actor=agent.actor.state_dict(), observer=saved['model'],
                               base=cfg['base_sha256'], name=name, iteration=it, validation=stats)
                path = args.output/f'{name}_{it:03}.pt'
                save(path, payload)
                with path.open('rb') as file:
                    os.fsync(file.fileno())
        seconds = monotonic()-start
        row.update(elapsed=round(seconds, 2), fps=round(steps/seconds))
        print(json.dumps(row), flush=True)
        with (args.output/'metrics.jsonl').open('a') as file:
            file.write(json.dumps(row)+'\n')
            file.flush()
            if check:
                os.fsync(file.fileno())
        write_status(args.output, 'trained' if it == args.iterations else 'training', **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'observer', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=32)
    parser.add_argument('--envs', type=int, default=1024)
    parser.add_argument('--horizon', type=int, default=280)
    parser.add_argument('--seed', type=int, default=121512)
    parser.add_argument('--eval-every', type=int, default=8)
    args = parser.parse_args()
    if min(args.iterations, args.eval_every) < 1 or args.envs < 32 or args.horizon < WINDOW+101:
        parser.error('Invalid rollout dimensions')
    cfg = dict(version=VERSION, base_sha256=digest(BASE), bank_sha256=digest(args.bank),
               observer_sha256=digest(args.observer), weights=WEIGHTS, std=STD,
               device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               code={p.name:digest(p) for p in Path(__file__).parent.glob('residual_*.py')},
               **{k:str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    args.output.mkdir(exist_ok=True, parents=True)
    with record_run(args.output, cfg, BASE):
        write_json(args.output/'config.json', cfg)
        train(args, cfg)
