"""Offline training and paired nominal evaluation for single-motion produce throws."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from . import produce_direct_train as dt
from . import produce_flow as flow
from .produce_flow import direct, ppo


def init(collect=False, settle=False, incline=False):
    global env, reference, previous, refine
    refine = settle
    previous = direct.load(flow.PRIOR)['head']
    if collect:
        env = flow.WarmStart()
    else:
        env = flow.Flow()
        env.incline = incline
        if incline:
            previous = direct.load(flow.OUT/'selected.npz')
        reference = flow.Flow() if incline else flow.Measured()


def demo(job):
    name, seed, noise = job
    env.noise = noise
    row, _, _ = env.trial(name, seed, previous)
    return np.array(env.labels), row['status']


def collect(args):
    jobs = [(name, args.seed+i, (0., 1., 2., 3.)[i%4]) for i in range(args.sessions) for name in ppo.NAMES]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'),
                             initializer=init, initargs=(True,)) as pool:
        labels, status = zip(*pool.map(demo, jobs, chunksize=2))
    data = np.vstack([x for x in labels if len(x)])
    print(data.shape, Counter(status), flush=True)
    np.save(args.out/'bootstrap.npy', data)


def network(out=8):
    from torch import nn
    return nn.Sequential(nn.Linear(flow.OBS, 192), nn.SiLU(),
                         nn.Linear(192, 192), nn.SiLU(),
                         nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, out))


def bootstrap(args):
    import torch
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    actor = network().to(args.device)
    data = torch.from_numpy(np.load(args.out/'bootstrap.npy')).to(args.device)
    opt = torch.optim.AdamW(actor.parameters(), lr=.002, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=3.e-5)
    start = monotonic()
    for epoch in range(1, args.epochs+1):
        losses = []
        for ids in torch.randperm(len(data), device=args.device).split(2048):
            x, y = data[ids].split([flow.OBS, 8], dim=1)
            e = (actor(x)-y).square()
            loss = (e[:, :7].mean(1)+.06*e[:, 7]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sched.step()
        if epoch % 30 == 0 or epoch == args.epochs:
            dt.save(args.out/'initial.npz', actor)
            print(epoch, torch.stack(losses).mean().item(), round(monotonic()-start, 2), flush=True)


def rollout(job):
    name, seed, policy, train = job
    t = reference if policy is None else env
    row, batch = t.trial(name, seed, previous if policy is None else policy, train)
    if not train:
        return row
    if not batch:
        # A failure before closure is outside this policy's action window.
        return row, None
    batch[-1][3] += terminal(row, refine)
    return row, np.stack([np.concatenate((x, action, mean, np.float32([reward])))
                         for x, action, mean, reward in batch])


def evaluate(pool, policy, seed, count):
    return list(pool.map(rollout, [(name, seed+i, policy, False)
                                   for i in range(count) for name in ppo.NAMES]))


def stats(rows):
    ok = [r for r in rows if r['status'] == 'ok']

    def median(key):
        return round(float(np.median([r[key] for r in ok])), 4) if ok else None

    return dict(total=len(rows), passed=len(ok), arc=sum(r['arc'] for r in rows),
                steep_arc=sum(r['shallow_ms'] == 0 and r['arc'] for r in ok),
                uninterrupted=sum(r['slow_ms'] == 0 and r['arc'] for r in ok),
                no_slow=sum(r['slow_ms'] == 0 for r in ok),
                ms=median('close_to_release_ms'), slow=median('slow_ms'),
                minimum=median('min_speed'), rise=median('rise_m'), flight=median('flight'),
                path=median('path_m'), descent_mm=median('descent_mm'),
                flat_ms=median('flat_ms'), simultaneous_ms=median('simultaneous_ms'),
                shallow_ms=median('shallow_ms'), shallow_cm=median('shallow_cm'),
                low_angle_deg=median('low_angle_deg'), horizontal_cm=median('horizontal_cm'),
                peak=max(r['peak'] for r in rows), status=dict(Counter(r['status'] for r in rows)))


def evaluation_stats(rows):
    info = stats(rows)
    ok = [r for r in rows if r['status'] == 'ok']
    if ok:
        info['fruit'] = {key: round(float(np.median([r['fruit'][key] for r in ok])), 4)
                         for key in ok[0]['fruit']}
        info['min_angle_deg'] = round(float(np.median([r['min_angle_deg'] for r in ok])), 3)
        info['no_shallow'] = sum(r['shallow_ms'] == 0 for r in ok)
        info['fruit_no_shallow'] = sum(r['fruit']['shallow_ms'] == 0 for r in ok)
        info['shallow_p90_cm'] = round(float(np.percentile([r['shallow_cm'] for r in ok], 90)), 3)
    return info


def paired(pool, args):
    checkpoint = args.start or args.out/'selected.npz'
    report = {}
    for key, policy in [('previous', None), ('flow', direct.load(checkpoint))]:
        rows = evaluate(pool, policy, args.seed, args.count)
        (args.out/f'{key}_{args.seed}.json').write_text(json.dumps(rows, indent=2))
        report[key] = dict(all=evaluation_stats(rows), by_prop={
            n: evaluation_stats([r for r in rows if r['name'] == n]) for n in ppo.NAMES
        })
        print(key, report[key]['all'], flush=True)
        if policy is None:
            baseline = rows
    matched = []
    for old, new in zip(baseline, rows, strict=True):
        if any(old.get(k) != new.get(k) for k in ('name', 'seed', 'placement')):
            raise RuntimeError('Paired evaluation requires identical placements')
        if old['status'] == new['status'] == 'ok':
            matched.append((old, new))
    if matched:
        report['both_passed'] = {key: evaluation_stats(group) for key, group in
                                 zip(('previous', 'flow'), zip(*matched))}
    report['checkpoint'] = str(checkpoint)
    report['baseline'] = str(flow.OUT/'selected.npz' if args.incline else flow.PRIOR)
    (args.out/f'paired_{args.seed}.json').write_text(json.dumps(report, indent=2))


def terminal(row, settle=False):
    good = row['status'] == 'ok'
    value = (5.*good + 2.*row['arc'] + 1.7*min(row['rise_m']/.075, 1.)
             -.5*max(0., row['peak']-3.8)**2)
    if 'impact' in row:
        value -= 4.*np.linalg.norm(np.array(row['impact'][:2])-[-.30, -.44])
        if settle:
            # Encourage a margin to the walls both at first impact and after rolling.
            x0, x1, y0, y1 = flow.toss.TRAY
            center = np.array([(x0+x1)/2, (y0+y1)/2])
            value += 4.*good
            for key in ('impact', 'end'):
                value += 2.5*(1.-np.linalg.norm(np.array(row[key][:2])-center)/.24)
    if row['status'] in ('recontact', 'recontact_ms', 'speed', 'joint_limit', 'collision', 'grasp'):
        value -= 2.
    return float(value)


def update(actor, critic, pi, vf, batches, device, clock_gain=1.):
    import torch
    data = np.vstack(batches)
    x, a, mu = torch.from_numpy(data[:, :-1]).to(device).split([flow.OBS, 8, 8], dim=1)
    std = torch.as_tensor(flow.SIGMA, device=device)
    with torch.no_grad():
        val = critic(x).flatten()
        adv = dt.advantages(data[:, -1], val.cpu().numpy(), list(map(len, batches)), lam=.975)
        adv = torch.from_numpy(adv).to(device)
        target = val+adv
        adv = (adv-adv.mean())/adv.std().clamp_min(.01)
        old = -.5*((a-mu)/std).square().sum(1)
    kl = 0.
    for _ in range(5):
        if kl < .022:
            mean = actor(x)
            ratio = (-.5*((a-mean)/std).square().sum(1)-old).exp()
            loss = -torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2)).mean()
            pi.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            # The elapsed-time columns are active for just one step per throw.
            # Scale their Adam step separately, keeping feedback weights shared.
            clock = actor[0].weight[:, -flow.LIMIT:]
            if clock_gain != 1.:
                before = clock.detach().clone()
            pi.step()
            with torch.no_grad():
                if clock_gain != 1.:
                    clock.copy_(before + clock_gain*(clock-before))
                kl = float(.5*((actor(x)-mu)/std).square().sum(1).mean().item())
        critic_loss = (critic(x).flatten()-target).square().mean()
        vf.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.)
        vf.step()
    return dict(samples=len(data), kl=round(kl, 6), mean_return=float(data[:, -1].sum()/len(batches)))


def selection_score(rows, settle, incline=False):
    score = 0.
    for row in rows:
        if row['status'] == 'ok':
            score += (5. if settle else 3.) + 2.*row['arc']
            score += min(row['min_speed']/.25, 1.)
            score -= .002*row['flat_ms'] + .005*row['slow_ms']
            if incline:
                score += 2.*np.clip(row['low_angle_deg']/34., 0., 1.)
                score -= .16*row['shallow_cm'] + .003*row['shallow_ms']
    return score


def train(args, pool):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    actor = network()
    initial = direct.load(args.start or args.out/'initial.npz')
    actor.load_state_dict({k: torch.from_numpy(v) for k, v in initial.items()})
    actor.to(args.device)
    critic = network(1).to(args.device)
    pi = torch.optim.Adam(actor.parameters(), lr=args.lr)
    vf = torch.optim.Adam(critic.parameters(), lr=.001)
    best = -np.inf
    start = monotonic()
    with (args.out/'ppo.jsonl').open('x') as log:
        (args.out/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
        for step in range(args.steps+1):
            policy = dt.weights(actor)
            if step % (20 if args.settle else 10) == 0 or step == args.steps:
                val = evaluate(pool, policy, 570000, 16)
                if args.settle:
                    val += evaluate(pool, policy, 571000, 32)
                info = stats(val)
                score = selection_score(val, args.settle, args.incline)
                dt.save(args.out/f'ppo_{step:03d}.npz', actor)
                if step and score > best:
                    dt.save(args.out/'selected.npz', actor)
                    (args.out/'selection.json').write_text(json.dumps(dict(step=step,score=score,**info)))
                    best = score
                print('validation', step, round(score, 2), info, flush=True)
            if step == args.steps:
                break
            jobs = [(n, args.seed+step*args.batch+i, policy, True)
                    for i in range(args.batch) for n in ppo.NAMES]
            runs, batches = zip(*pool.map(rollout, jobs))
            batches = [b for b in batches if b is not None]
            if not batches:
                raise RuntimeError('No pick survived to the first PPO action')
            result = update(actor, critic, pi, vf, batches, args.device, args.clock_gain)
            result.update(step=step+1, seconds=round(monotonic()-start, 2), **stats(runs))
            print(json.dumps(result), file=log, flush=True)
            if step % 5 == 0:
                print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['collect', 'bootstrap', 'ppo', 'eval'])
    p.add_argument('--seed', type=int)
    p.add_argument('--out', type=Path)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=240)
    p.add_argument('--sessions', type=int, default=600)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--lr', type=float, default=1.2e-5)
    p.add_argument('--clock-gain', type=float, default=1.)
    p.add_argument('--steps', type=int, default=340)
    p.add_argument('--start', type=Path)
    p.add_argument('--settle', action='store_true', help='Emphasize settled tray position in PPO refinement')
    p.add_argument('--incline', action='store_true', help='Train or compare against the previous Flow policy')
    p.add_argument('--count', type=int, default=100)
    args = p.parse_args()
    if args.incline:
        if args.mode not in ('ppo', 'eval'):
            p.error('--incline applies to ppo and eval only')
        args.settle = True
        args.out = args.out or flow.INCLINE
        if args.seed is None:
            args.seed = 590000 if args.mode == 'ppo' else 610000
        if args.mode == 'ppo':
            args.start = args.start or flow.OUT/'selected.npz'
    if args.seed is None:
        args.seed = dict(collect=530000, bootstrap=817, ppo=548000, eval=580000)[args.mode]
    if args.out is None:
        args.out = flow.OUT if args.mode == 'eval' or args.settle else flow.INITIAL
    if args.mode == 'ppo' and args.settle and args.start is None:
        args.start = flow.INITIAL/'selected.npz'
    if min(args.count, args.steps, args.batch, args.epochs, args.sessions, args.workers) < 1:
        p.error('All counts must be positive')
    if args.seed < 0 or args.lr <= 0 or args.clock_gain <= 0:
        p.error('Expected a nonnegative seed and positive learning rates')
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == 'collect':
        return collect(args)
    if args.mode == 'bootstrap':
        return bootstrap(args)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(False, args.settle, args.incline),
                             mp_context=mp.get_context('fork')) as pool:
        if args.mode == 'ppo':
            # Start CPU workers before initializing the learner's CUDA context.
            list(pool.map(abs, range(args.workers)))
            return train(args, pool)
        paired(pool, args)


if __name__ == '__main__':
    main()
