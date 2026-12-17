"""Imitation initialization and on-policy training for produce_direct."""
import argparse
import json
import time

import numpy as np

from . import produce_direct as direct


def networks(jaw_inputs=14):
    import torch
    from torch import nn

    def layers(size, hidden, out):
        modules = []
        for h in hidden:
            modules.extend([nn.Linear(size, h), nn.SiLU()])
            size = h
        return nn.Sequential(*modules, nn.Linear(size, out))

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = layers(direct.OBS, [128, 128, 128], 7)
            self.jaw = layers(jaw_inputs, [48, 48], 1)

        def forward(self, x):
            return torch.cat((self.arm(x), self.jaw(x[:, :jaw_inputs])), dim=1)

    return Actor(), layers(direct.OBS, [128, 128], 1)


def weights(actor):
    return {k: v.detach().cpu().numpy().copy() for k, v in actor.state_dict().items()}


def save(path, actor):
    np.savez(path, **weights(actor))


def clone(args):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, _ = networks()
    actor.to(device)
    data = torch.from_numpy(np.load(args.out/'demos.npy')).to(device)
    if args.extra:
        base = direct.load(args.out/'bc.npz')
        actor.load_state_dict({k: torch.from_numpy(v) for k, v in base.items()})
        data = torch.cat([data, torch.from_numpy(np.load(args.out/'extra.npy')).to(device)])
    optimizer = torch.optim.AdamW(actor.parameters(), lr=.001 if args.extra else .003, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=4e-5)
    start = time.monotonic()
    print('cloning', data.shape, device, flush=True)
    for epoch in range(1, args.epochs+1):
        losses = []
        for idx in torch.randperm(len(data), device=device).split(4096):
            batch = data[idx]
            x, y = batch[:, :direct.OBS], batch[:, direct.OBS:]
            err = actor(x)-y
            arm = err[:, :7].square().mean(dim=1)
            # Emphasize final alignment and contact rather than large transients.
            loss = (arm*(1+2*x[:, 5])+.1*err[:, 7].square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        if epoch % 25 == 0 or epoch == args.epochs:
            print(epoch, torch.stack(losses).mean().item(), round(time.monotonic()-start, 1), flush=True)
            save(args.out/('da.npz' if args.extra else 'bc.npz'), actor)



def advantages(rewards, values, lengths, gamma=.996, lam=.95):
    # Never bootstrap across a reset, including early collision and tray failures.
    result = np.empty_like(rewards)
    stop = 0
    for n in lengths:
        stop += n
        last = nxt = 0.
        for i in range(stop-1, stop-n-1, -1):
            delta = rewards[i]+gamma*nxt-values[i]
            last = delta+gamma*lam*last
            result[i] = last
            nxt = values[i]
    assert stop == len(rewards)
    return result


def update(actor, critic, optimizers, episodes, device):
    import torch
    lengths = [len(e) for e in episodes]
    data = np.vstack(episodes)
    x, actions, old = torch.from_numpy(data[:, :-1]).to(device).split((direct.OBS, 8, 8), 1)
    sigma = torch.from_numpy(direct.STD).to(device)
    with torch.no_grad():
        values = critic(x).flatten()
        adv = advantages(data[:, -1], values.cpu().numpy(), lengths)
        adv = torch.from_numpy(adv).to(device)
        target = values+adv
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        old_logp = -.5*((actions-old)/sigma).square().sum(1)
    pi, vf = optimizers
    steps, kl = 0, 0.
    for epoch in range(4):
        for idx in torch.randperm(len(x), device=device).split(2048):
            if kl < .025:
                mean = actor(x[idx])
                logp = -.5*((actions[idx]-mean)/sigma).square().sum(1)
                ratio = torch.exp(logp-old_logp[idx])
                gain = torch.minimum(adv[idx]*ratio, adv[idx]*ratio.clamp(.8, 1.2))
                pi.zero_grad(set_to_none=True)
                (-gain.mean()).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                pi.step()
                steps += 1
            loss = (critic(x[idx]).flatten()-target[idx]).square().mean()
            vf.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.)
            vf.step()
        with torch.no_grad():
            kl = float((.5*((actor(x)-old)/sigma).square().sum(1)).mean().item())
    return dict(kl=kl, actor_steps=steps, value_loss=float(loss.item()),
                reward=float(data[:, -1].sum()/len(episodes)), samples=len(data))


def score(report, focus=False):
    s, j = report['summary'], report['joints']
    # Select among PPO updates using verification, time and all physical costs.
    v = np.array(j['speed_rad_s']['rms'])/3.6
    a = np.array(j['accel_rad_s2']['rms'])/48
    tau = np.array(j['torque_Nm']['rms'])/direct.TORQUE
    cost = np.mean(v**2+a**2+tau**2)+np.std(v**2+.5*tau**2)
    if focus:
        cost += .20*max(0., s['peak']-3.5)
        cost += .08*max(0., max(j['accel_rad_s2']['peak'])/48.-1.)
        cost += .08*max(0., np.max(j['torque_Nm']['peak']/direct.TORQUE)-.8)
    return (s['complete'], s['passed'], -s['seconds']/max(s['passed'], 1)-float(cost))


def train(args):
    import torch
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = torch.device(args.device)
    from . import produce_dr as dr
    actor, critic = networks(16 if args.dr else 14)
    backend = dr if args.dr else direct
    if not args.resume:
        base = direct.load(args.start or args.out/'da.npz')
        if args.dr and base['jaw.0.weight'].shape[1] == 14:
            base['jaw.0.weight'] = np.pad(base['jaw.0.weight'], ((0, 0), (0, 2)))
        actor.load_state_dict({k: torch.from_numpy(v) for k, v in base.items()})
    actor.to(device)
    critic.to(device)
    opts = (torch.optim.Adam(actor.parameters(), lr=args.lr),
            torch.optim.Adam(critic.parameters(), lr=.001))
    selector = direct.ppo.load(direct.fast.CHECKPOINT)
    start = time.monotonic()
    best = None
    total = 0
    first = 1
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=True)
        if ck['seed'] != args.seed or ck['std'] != direct.STD.tolist():
            raise ValueError('Resume seed or exploration noise mismatch')
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        for optimizer, state in zip(opts, ck['optimizers'], strict=True):
            optimizer.load_state_dict(state)
        first, total = ck['step']+1, ck['samples']
        if 'rng' in ck:
            torch.set_rng_state(ck['rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(ck['cuda_rng'])
        if first > args.updates:
            raise ValueError('No updates left')
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/'ppo.jsonl').open('x') as log, ProcessPoolExecutor(
            args.workers, initializer=backend.initialize, initargs=(selector, args.focus),
            mp_context=mp.get_context('spawn')) as pool:
        (args.out/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
        for step in range(first, args.updates+1):
            # Freeze the actor across all workers for this on-policy batch.
            policy = weights(actor)
            offset = args.seed+(step-1)*args.sessions
            jobs = [(policy, offset+i, args.count, True) for i in range(args.sessions)]
            if args.dr:
                jobs = [(*job, dr.training_strength(step, i), dr.GROUPS)
                        for i, job in enumerate(jobs)]
            runs, batches, penalties = zip(*pool.map(backend.episode, jobs))
            metric = update(actor, critic, opts, batches, device)
            total += metric['samples']
            metric.update(step=step, total=total, rollouts=direct.fast.summary(runs),
                          penalties=dict(zip(direct.PENALTIES, np.mean(penalties, axis=0).tolist())))
            if step % 8 == 0 or step == args.updates:
                save(args.out/f'ppo_{step:03d}.npz', actor)
                if args.dr:
                    report = dr.evaluate(pool, weights(actor), 371000, 32, 3, 1.35)
                else:
                    report = direct.assess(pool, weights(actor), 280000, 12, 6)
                metric['validation'] = report['summary']
                current = score(report, args.focus)
                metric['score'] = current
                (args.out/f'val_{step:03d}.json').write_text(json.dumps(report))
                if best is None or current > best:
                    save(args.out/'best.npz', actor)
                    best = current
                    metric['selected'] = True
                torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(),
                                optimizers=[o.state_dict() for o in opts], step=step,
                                seed=args.seed, samples=total, std=direct.STD.tolist(),
                                rng=torch.get_rng_state(), cuda_rng=(torch.cuda.get_rng_state()
                                if device.type == 'cuda' else None)),
                           args.out/'last.pt')
            metric['seconds'] = time.monotonic()-start
            print(json.dumps(metric), file=log, flush=True)
            print(step, total, round(metric['kl'], 5), round(metric['reward'], 2),
                  metric['rollouts']['passed'], metric.get('validation', ''), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', default=175, type=int)
    parser.add_argument('--seed', default=47, type=int)
    parser.add_argument('--out', type=direct.Path, default=direct.OUT)
    parser.add_argument('--extra', action='store_true')
    parser.add_argument('--ppo', action='store_true')
    parser.add_argument('--focus', action='store_true')
    parser.add_argument('--dr', action='store_true', help='Use randomized physics and pose measurements')
    parser.add_argument('--updates', type=int, default=48)
    parser.add_argument('--sessions', type=int, default=12)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-5)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--start', type=direct.Path)
    source.add_argument('--resume', type=direct.Path)
    args = parser.parse_args()
    if min(args.updates, args.sessions, args.workers, args.count, args.epochs) < 1:
        parser.error('positive counts required')
    if args.ppo:
        train(args)
    else:
        clone(args)
