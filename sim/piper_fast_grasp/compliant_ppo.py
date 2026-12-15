"""Paired categorical PPO on GPU. The base Student and all MIT gains stay frozen."""
import argparse
import json
import math
from pathlib import Path
from time import monotonic

import mujoco
import torch
from torch import nn

from .compliant_eval import BASE
from .compliant_gpu import Worlds
from .compliant_policy import DECISIONS, MODES, PERIOD, VERSION, OptionActor, Window, features, network
from .mit_ppo import save
from .mit_student import digest
from .run_record import record_run, write_json, write_status

STIFFNESS = 500.  # desired lateral N/m, not motor gains
ALPHA = 1.-math.exp(-.01/.07)
WEIGHTS = {'push': 0., 'soft': .22, 'strong': .65}


class PPO:
    def __init__(self, cfg):
        self.actor = OptionActor(cfg['extended']).cuda()
        self.critic = network(1).cuda()
        nn.init.orthogonal_(self.actor[-1].weight, .02)
        with torch.no_grad():
            self.actor[-1].bias.zero_()
            if cfg['extended']:
                self.actor[-1].bias[1] = -1.
                self.actor[-1].bias[3] = -1.5
            else:
                self.actor[-1].bias[0] = 2.85
        self.opt = torch.optim.Adam([dict(params=self.actor.parameters(), lr=cfg['lr']),
                                    dict(params=self.critic.parameters(), lr=.002)], eps=1e-5, fused=True)
        self.epochs = cfg['epochs']

    def update(self, batch):
        # Complete finite episodes, with the entire post-grasp outcome credited
        # to the last decision. Skip ticks where the jaw has already closed.
        obs, act, logp, active, returns = batch
        x, a, old, ret = [field[active] for field in (obs, act, logp, returns)]
        with torch.no_grad():
            adv = ret-self.critic(x).squeeze(-1)
            adv = (adv-adv.mean())/(adv.std()+1e-7)
        for _ in range(self.epochs):
            for ix in torch.randperm(len(x), device='cuda').split(2048):
                lp = self.actor(x[ix]).log_softmax(-1)
                delta = lp.gather(1, a[ix, None]).squeeze(1)-old[ix]
                ratio = delta.exp()
                clipped = torch.minimum(adv[ix]*ratio, adv[ix]*ratio.clamp(.8, 1.2))
                entropy = -(lp*lp.exp()).sum(1)
                v = self.critic(x[ix]).squeeze(-1)
                loss = -clipped.mean()-.01*entropy.mean()+.25*(v-ret[ix]).square().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for net in (self.actor, self.critic):
                    nn.utils.clip_grad_norm_(net.parameters(), 1.)
                self.opt.step()
            with torch.no_grad():
                delta = self.actor(x).log_softmax(-1).gather(1, a[:, None]).squeeze(1)-old
                kl = float((delta.exp()-1.-delta).mean())
                if not math.isfinite(kl):
                    raise RuntimeError('Nonfinite PPO update')
                if kl > .025:
                    break
        return dict(kl=round(kl, 5), decisions=len(x))


def spring_loss(position, nominal, target):
    """Tracking cost for a virtual, damped lateral offset relative to the unpushed motion."""
    return 1.-torch.exp(-.5*((position-nominal-target)/.008).square().sum(1))


def schedule(n, copies, total, validation):
    gen = torch.Generator(device='cuda').manual_seed(54138) if validation else None
    first, last = (total-512, total) if validation else (0, total-512)
    indices = torch.randint(first, last, (n,), generator=gen, device='cuda')
    prob, angle, strength, start, span = torch.rand(5, n, generator=gen, device='cuda')
    angle = angle*(2*math.pi)
    force = torch.stack((angle.cos(), angle.sin()), 1)*((5.+11.*strength)*(prob >= .25))[:, None]
    onset = (2.+17.*start).long()
    ticks = (8.+18.*span).long()
    return (indices.repeat(copies), force.repeat(copies, 1), onset.repeat(copies), ticks.repeat(copies))


@torch.no_grad()
def rollout(w, agents, cfg, validation=False):
    n, count = cfg['envs'], len(agents)
    index, force, onset, duration = schedule(n, count, len(w.bank['seed']), validation)
    w.reset(index)
    strength = force.norm(dim=1)
    pushed = strength > 0
    weights = torch.as_tensor(list(cfg['weights'].values()), device='cuda').repeat_interleave(n)
    window = Window(index, cfg['extended'])
    mode = torch.zeros_like(index)
    last = torch.zeros(w.n, 12, device='cuda')
    offset = torch.zeros_like(force)
    running = torch.zeros_like(strength)
    tracking = torch.zeros_like(strength)
    cost_sum = torch.zeros_like(strength)
    steps = []
    # Approximate the CPU 1 kHz steady contact test at control ticks for training.
    steady = torch.zeros_like(mode)
    best = torch.zeros_like(mode)
    minimum = maximum = w.q[:, :3].clone()
    for t in range(cfg['horizon']):
        x = w.observe()
        if t % window.period == 0:
            if 0 < t <= PERIOD*DECISIONS:
                steps[-1].append(running)
                running = torch.zeros_like(strength)
            if t < PERIOD*DECISIONS:
                obs = features(x, last, window.mode)
                logits = torch.cat([p.actor(b) for p, b in zip(agents, obs.split(n))])
                if validation:
                    sample = logits.argmax(1)
                else:
                    noise = torch.empty(n, len(MODES), device='cuda').exponential_().log()
                    sample = (logits-noise.repeat(count, 1)).argmax(1)
                logp = logits.log_softmax(-1).gather(1, sample[:, None]).squeeze(1)
                active, mode = window.decide(sample, w.z, w.width, ~w.invalid)
                steps.append([obs, sample, logp, active])
                last = x
                # Each intervention delays closure, particularly on the free-motion control.
                running -= (active & (mode != 0))*torch.where(pushed, .07, .30)
            else:
                mode = torch.zeros_like(mode)
        pulse = (onset <= t) & (t < onset+duration)
        applied = force*pulse[:, None]
        w.step(x, mode, applied)
        if t < w.reference.shape[1]-1:
            offset += ALPHA*(applied/STIFFNESS-offset)
            valid = pushed & (t >= onset) & (t < onset+duration+8) & (t+1 < w.length)
            loss = spring_loss(w.tip[:, :2], w.reference[:, t+1], offset)
            cost_sum += loss*valid
            tracking += valid
            running -= weights*loss*valid
        pos = w.q[:, :3]
        minimum = torch.minimum(minimum, pos)
        maximum = torch.maximum(maximum, pos)
        contact = (w.s[:, 2] >= 10) & (pos[:, 2] >= w.z0+.20)
        reset = (steady == 0) | ((maximum-minimum).norm(dim=1) > .003)
        minimum = torch.where(reset[:, None], pos, minimum)
        maximum = torch.where(reset[:, None], pos, maximum)
        steady = torch.where(contact, torch.where(reset, 1, steady+1), 0)
        best = torch.maximum(best, steady)
    if w.overflow.numpy()[0] or not torch.isfinite(w.q).all() or not torch.isfinite(cost_sum).all():
        raise RuntimeError('Nonfinite physics or insufficient contact capacity')
    win = (best >= 101) & ~w.invalid
    task = (1.*(w.s[:, 3] > 0)+3.*(w.height/.20).clamp(0., 1.)+
            2.*(best/101.).clamp(0., 1.)+4.*win)
    outcome = torch.where(w.invalid, -2., task)
    obs, actions, lp, active, rewards = (torch.stack(field) for field in zip(*steps, strict=True))
    # Credit the terminal task and any remaining spring cost to preceding decisions.
    future = running+outcome
    for t in reversed(range(len(rewards))):
        future = rewards[t]+future
        rewards[t] = future
    metrics = torch.stack((win & ~pushed, ~pushed, win & pushed, pushed, w.invalid, cost_sum,
                           tracking, (w.s[:, 0] > 0), (w.s[:, 1] > 0), rewards[0]), 1)
    result = []
    for i, m in enumerate(metrics.split(n)):
        c, nc, s, ns, bad, cost, ticks, table, top, score = m.sum(0).tolist()
        stats = dict(clean=c/max(nc, 1), pushed=s/max(ns, 1), spring=cost/max(ticks, 1),
                     invalid=bad/n, table=table/n, top=top/n, reward=score/n)
        batch = [field[:, i*n:(i+1)*n] for field in (obs, actions, lp, active, rewards)]
        result.append((batch, {key:round(v, 5) for key, v in stats.items()}))
    return result


def train(cfg, out):
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    n = cfg['envs']*len(cfg['weights'])
    w = Worlds(n, Path(cfg['base']), Path(cfg['bank']))
    if len(w.bank['seed']) <= 512:
        raise ValueError('Reserve 512 layouts for validation')
    agents = [PPO(cfg) for _ in cfg['weights']]
    for p in agents[1:]:
        p.actor.load_state_dict(agents[0].actor.state_dict())
        p.critic.load_state_dict(agents[0].critic.state_dict())
    best = {}
    total = 0
    started = monotonic()
    for it in range(1, cfg['iterations']+1):
        data = rollout(w, agents, cfg)
        total += n*cfg['horizon']
        row = dict(iteration=it, steps=total)
        for (name, p), (batch, stats) in zip(zip(cfg['weights'], agents), data):
            row[name] = dict(**stats, **p.update(batch))
        if it % cfg['eval_every'] == 0 or it in (1, cfg['iterations']):
            val = rollout(w, agents, cfg, validation=True)
            for (name, p), (_, stats) in zip(zip(cfg['weights'], agents), val):
                row[name]['validation'] = stats
                checkpoint = dict(version=VERSION, extended=cfg['extended'], base=cfg['base_sha256'], iteration=it,
                                  steps=total//len(agents), actor=p.actor.state_dict(), name=name,
                                  weight=cfg['weights'][name], validation=stats)
                save(out/f'{name}_{it:03}.pt', checkpoint)
                score = stats['pushed']+.5*stats['clean']-.4*stats['spring']
                if name not in best or score > best[name]['score']:
                    best[name] = dict(score=score, iteration=it, **stats)
                    save(out/f'{name}.pt', checkpoint)
                save(out/f'{name}_latest.pt', dict(**checkpoint, critic=p.critic.state_dict(),
                                                   optimizer=p.opt.state_dict(), rng=torch.cuda.get_rng_state()))
            write_json(out/'selection.json', best)
        row.update(fps=round(total/(monotonic()-started)), elapsed=round(monotonic()-started, 2))
        print(json.dumps(row), flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        write_status(out, 'training', **row)
    write_status(out, 'trained', total, best=best, fps=row['fps'], elapsed=row['elapsed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--envs', type=int, default=1536, help='Parallel worlds per variant')
    parser.add_argument('--horizon', type=int, default=230, help='100 Hz steps from approach entry')
    parser.add_argument('--iterations', type=int, default=64)
    parser.add_argument('--eval-every', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=.0009)
    parser.add_argument('--extended', action='store_true', help='Use longer recovery options with an XY prior')
    parser.add_argument('--seed', type=int, default=121501)
    args = parser.parse_args()
    if min(args.iterations, args.epochs, args.eval_every) < 1 or args.envs < 32:
        parser.error('Positive update counts and at least 32 worlds required')
    if args.horizon < PERIOD*DECISIONS+101:
        parser.error('Leave time for one second of holding beyond the recovery window')
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(algorithm='categorical PPO', version=VERSION, weights=WEIGHTS,
               stiffness=STIFFNESS, alpha=ALPHA, base_sha256=digest(args.base), bank_sha256=digest(args.bank),
               device=torch.cuda.get_device_name(), mujoco=mujoco.__version__, torch=str(torch.__version__),
               code={p.name:digest(p) for p in Path(__file__).parent.glob('compliant_*.py')})
    args.output.mkdir(exist_ok=True, parents=True)
    with record_run(args.output, cfg, args.base):
        write_json(args.output/'config.json', cfg)
        train(cfg, args.output)


if __name__ == '__main__':
    main()
