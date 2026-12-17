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
from .residual_policy import (MAX_PUSH_TICKS, OUTPUTS, PERIOD, SUSTAIN_VERSION, SUSTAIN_WINDOW, TOUCH_K,
                              TOUCH_VERSION, TRANSIT_VERSION, VERSION, WIDE_VERSION, WINDOW, XYZ_VERSION,
                              Z_MAX, Z_MIN, Response, TransitResponse, duration_ticks, integrate, network, spatial_force)
from .run_record import record_run, write_json, write_status

WEIGHTS = {'task': 0., 'soft': .65, 'strong': 1.5}
STD = .38


class Learner:
    def __init__(self, axes=2, transit=False):
        self.actor = network(axes=axes, transit=transit).cuda()
        self.critic = network(1, axes=axes, transit=transit).cuda()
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
def rollout(world, estimator, agents, horizon, validation=False, touch=False, wide=False, sustain=False):
    w = world
    copies = len(agents)
    n = w.n//copies
    ids, drive, onset, span = schedule(n, copies, len(w.bank['seed']), validation)
    w.reset(ids)
    gen = torch.Generator(device='cuda').manual_seed(19381) if validation else None
    u, v = torch.rand(2, n, generator=gen, device='cuda')
    axes = w.reference.shape[-1]
    transit = 'crossing' in w.bank
    window = SUSTAIN_WINDOW if sustain else WINDOW
    if sustain and not (wide and touch and transit and axes == 3):
        raise ValueError('Long pushes need an XYZ range policy and transit snapshots')
    if axes == 3:
        drive = spatial_force(drive[:n], *torch.rand(2, n, generator=gen, device='cuda')).repeat(copies, 1)
    stiffness = (300.+350.*u).repeat(copies)
    if touch:
        p = torch.rand(n, generator=gen, device='cuda')
        if wide:
            # Stratify weak inputs and the 20 N endpoint. Share pulses between PPO arms.
            magnitude = torch.where(p < .3, .2+6.*p, 2.+(p-.3)*30.).clamp_max(20.)
            wave, duration = torch.rand(2, n, generator=gen, device='cuda')
            sine = ((wave >= .3) & (wave < .55)).repeat(copies)
            span = (duration_ticks(duration) if sustain else (8.+duration*28.).long()).repeat(copies)
            if sustain:
                # The snapshot already samples different phases of the approach.
                onset = torch.randint(0, 19, (n,), device='cuda', generator=gen).repeat(copies)
                drive = drive*(span > 0)[:, None]
            v = wave
        else:
            magnitude = torch.where(p < .8, 1.+5.*p, 5.+55.*(p-.8))
        drive = drive/drive.norm(dim=1, keepdim=True).clamp_min(1.)*magnitude.repeat(copies)[:, None]
        stiffness = (TOUCH_K[0]+(TOUCH_K[1]-TOUCH_K[0])*u).repeat(copies)
    environment = torch.where(v < .3, 150.+v*1300., 0.).repeat(copies)
    response = TransitResponse(stiffness, touch=touch, wide=wide) if transit else Response(stiffness, axes)
    dynamics = response.dynamics if transit else integrate
    anchor = torch.zeros_like(drive)
    airborne = torch.zeros_like(onset, dtype=torch.bool)
    weights = drive.new_tensor(list(WEIGHTS.values())).repeat_interleave(n)
    pushed = drive.norm(dim=1) > 0
    if sustain:
        span = span*pushed
        # Keep the total load-tracking penalty comparable to a 250 ms pulse.
        load_weight = 25./span.clamp_min(25)
        exposed = torch.zeros_like(span)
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
        if wide and t and t <= window:
            # Match the CPU Student's treatment of height history during recovery.
            minimum = torch.minimum(w.z, response.anchor[:, 2])
            w.minimum = torch.where((response.mix > 0) & (w.width > .047), minimum, w.minimum)
            x[:, 8] = (w.minimum-.02)/.025
        raw, tilt = w.prior(x)
        applied = torch.zeros_like(drive)
        if t < window:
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
            if transit:
                # Privileged anchor for evaluation and training loss only. The
                # policy reconstructs its own using feedback and the load estimate.
                anchor = torch.where((onset == t)[:, None], w.tip, anchor)
                airborne |= (onset == t) & pushed & (w.z >= .085)
            if sustain or t < w.reference.shape[1]-1:
                # A fraction of pushes come from a moving spring. Motion along the
                # drive relieves the contact, with no tensile force on separation.
                direction = drive/drive.norm(dim=1, keepdim=True).clamp_min(1.e-6)
                origin = anchor if transit else w.reference[:, t]
                retreat = ((w.tip[:, :axes]-origin)*direction).sum(1)
                resistance = environment*retreat
                if not sustain:
                    resistance = torch.where(t < w.length, resistance, 0.)
                force = (drive.norm(dim=1)-resistance).clamp(0., 20. if wide else 18.)
                if wide:
                    wave_gain = torch.sin(math.pi*(t-onset+.5)/span.clamp_min(1))
                    force = torch.where(sine, force*wave_gain, force)
                applied = direction*(force*pulse)[:, None]
                if sustain:
                    exposed += pulse
        else:
            action = raw
        w.advance(action, tilt, applied)
        if t < window:
            target = w.ctrl[:, :7]
            predicted = w.unloaded_velocity(q, velocity, w.width, target) if touch else None
            estimate = 10.*estimator(measurements(q, velocity, target, w.v[:, 6:13], predicted))
            # Force labels are privileged training data and never actor inputs.
            reference, speed = dynamics(reference, speed, applied, stiffness)
            cost = .025*(response.action-before).square().sum(1)+.003*response.action.square().sum(1)
            if sustain or t < w.reference.shape[1]-1:
                # The measured onset anchor remains valid beyond the 96-step
                # unpushed trace. Neither labels nor forces end with that trace.
                valid = pulse if sustain else pulse & (t+1 < w.length)
                nominal = anchor if transit else w.reference[:, t+1]
                desired = reference
                if wide:
                    close = ((.092+w.surface-anchor[:, 2])/.03).clamp(0., 1.)
                    desired = reference*(1.-.63*close[:, None])
                compliance = spring_loss(w.tip[:, :2], nominal[:, :2], desired[:, :2])
                if axes == 3:
                    # Keep lateral gradients when the frozen prior has already descended.
                    limits = (.046 if touch else .030, .195) if transit else (Z_MIN, Z_MAX)
                    if wide:
                        limits = (.056, .195)
                    z_target = (nominal[:, 2:3]+desired[:, 2:3]-w.surface).clamp(*limits)
                    vertical = spring_loss(w.tip[:, 2:3]-w.surface, z_target, 0.)
                    if transit:
                        compliance = .55*compliance+.45*vertical
                    else:
                        compliance = torch.where(drive[:, 2] != 0, .7*compliance+.3*vertical, compliance)
                if sustain:
                    cost = torch.where(pulse, cost*load_weight, cost)
                cost = cost+weights*compliance*valid*(load_weight if sustain else 1.)
                penalty = penalty+compliance*valid
                ticks = ticks+valid
            since = t-onset-span
            recovering = pushed & (since >= 6) & (since < 32)
            align = ((w.tip[:, :2]-w.xy)/.012).square().sum(1)
            if transit:
                near = ((.092+w.surface-anchor[:, 2])/.03).clamp(0., 1.)
                xy = torch.lerp(anchor[:, :2], w.xy, near[:, None])
                z = torch.lerp(anchor[:, 2], (anchor[:, 2]-w.surface).clamp(.052, .067)+w.surface, near)
                align = ((w.tip[:, :2]-xy)/.012).square().sum(1)+((w.tip[:, 2]-z)/.016).square()
                recovering = pushed & (since >= 9) & (since < (30 if touch else 25))
            cost = cost+.14*recovering*(1.-torch.exp(-.5*align))+.3*(~pushed & active)
            steps[-1][4] = steps[-1][4]-cost
        pos = w.q[:, :3]
        low, high = torch.minimum(low, pos), torch.maximum(high, pos)
        reset = (steady == 0) | ((high-low).norm(dim=1) > .003)
        low = torch.where(reset[:, None], pos, low)
        high = torch.where(reset[:, None], pos, high)
        grasp = (w.s[:, 2] >= 10) & (pos[:, 2] >= w.z0+.2)
        if sustain:
            grasp &= ~pushed | (t >= onset+span)
        steady = torch.where(grasp, torch.where(reset, 1, steady+1), 0)
        best = torch.maximum(best, steady)
    if w.overflow.numpy()[0] or not torch.isfinite(w.q).all() or not torch.isfinite(penalty).all():
        raise RuntimeError('Invalid physics or contact overflow')
    if sustain and not torch.equal(exposed, span):
        raise RuntimeError('Truncated load duration')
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
        if axes == 3:
            d = drive[j*n:(j+1)*n]
            won = win[j*n:(j+1)*n]
            horizontal = d[:, :2].norm(dim=1) > 0
            for label, mask in [('xy', horizontal & (d[:, 2] == 0)), ('up', ~horizontal & (d[:, 2] > 0)),
                                ('down', ~horizontal & (d[:, 2] < 0)), ('angled', horizontal & (d[:, 2] != 0))]:
                stats[label+'_n'], stats[label+'_won'] = torch.stack((mask.sum(), (mask & won).sum())).tolist()
            if transit:
                sky = airborne[j*n:(j+1)*n]
                stats['travel_n'], stats['travel_won'] = torch.stack((sky.sum(), (sky & won).sum())).tolist()
            if sustain:
                duration = span[j*n:(j+1)*n]
                for label, mask in [('short', (duration > 0) & (duration <= 25)),
                                    ('long', duration > 100), ('two_s', duration == MAX_PUSH_TICKS)]:
                    stats[label+'_n'], stats[label+'_won'] = torch.stack((mask.sum(), (mask & won).sum())).tolist()
                stats['scheduled_ticks'] = int(duration.sum())
        results.append(([u[:, j*n:(j+1)*n] for u in fields], {k: round(v, 5) for k, v in stats.items()}))
    return results


def train(args, cfg):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    w = Worlds(args.envs*len(WEIGHTS), BASE, args.bank)
    if len(w.bank['seed']) <= 512:
        raise ValueError('Reserve 512 layouts for validation')
    saved = torch.load(args.observer, map_location='cpu', weights_only=True)
    axes = 3 if args.xyz else 2
    if (saved['base'] != cfg['base_sha256'] or saved.get('axes', 2) != axes
            or w.bank['reference'].shape[-1] != axes or saved.get('transit', False) != args.transit
            or ('crossing' in w.bank) != args.transit or saved.get('touch', False) != args.touch
            or saved.get('wide', False) != args.wide):
        raise ValueError('Observer, reference bank and force axes must match')
    if args.touch:
        w.enable_prediction()
    model = observer(axes, wide=args.wide).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model'])
    learners = [Learner(axes, args.transit) for _ in WEIGHTS]
    if args.initial:
        initial = torch.load(args.initial, map_location='cpu', weights_only=True)
        if (initial['version'] not in (WIDE_VERSION, SUSTAIN_VERSION) or initial['base'] != saved['base']
                or initial['observer'].keys() != saved['model'].keys()
                or any(not torch.equal(v, saved['model'][k]) for k, v in initial['observer'].items())):
            raise ValueError('Initial range checkpoint and observer do not match')
        learners[0].actor.load_state_dict(initial['actor'])
        for agent in learners:
            agent.opt.param_groups[0]['lr'] = .00018
    for p in learners[1:]:
        p.actor.load_state_dict(learners[0].actor.state_dict())
        p.critic.load_state_dict(learners[0].critic.state_dict())
    start = monotonic()
    for it in range(1, args.iterations+1):
        steps = it*w.n*args.horizon
        row = dict(iteration=it, steps=steps)
        data = rollout(w, model, learners, args.horizon, touch=args.touch, wide=args.wide, sustain=args.sustain)
        for name, agent, (batch, stats) in zip(WEIGHTS, learners, data, strict=True):
            row[name] = dict(**stats, **agent.update(batch))
        check = it == 1 or it == args.iterations or it % args.eval_every == 0
        if check:
            val = rollout(w, model, learners, args.horizon, validation=True, touch=args.touch, wide=args.wide,
                          sustain=args.sustain)
            for name, agent, (_, stats) in zip(WEIGHTS, learners, val, strict=True):
                row[name]['validation'] = stats
                payload = dict(version=cfg['version'], actor=agent.actor.state_dict(), observer=saved['model'],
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
    parser.add_argument('--xyz', action='store_true')
    parser.add_argument('--transit', action='store_true')
    parser.add_argument('--touch', action='store_true', help='Train for light pushes with the predictive observer')
    parser.add_argument('--wide', action='store_true', help='Use the 0–20 N schedule and range observer')
    parser.add_argument('--sustain', action='store_true', help='Train with 0–2 s wrist loads and full recovery')
    parser.add_argument('--initial', type=Path, help='Warm-start all duration actors from a range checkpoint')
    args = parser.parse_args()
    if args.initial and not args.sustain:
        parser.error('--initial requires --sustain')
    if args.sustain and (not args.wide or args.horizon < SUSTAIN_WINDOW+101):
        parser.error('--sustain requires --wide and at least 357 steps, use --horizon 560 for grasp and hold')
    if args.wide and not args.touch:
        parser.error('--wide requires --touch')
    if args.touch and not args.transit:
        parser.error('--touch requires --transit --xyz')
    if args.transit and not args.xyz:
        parser.error('--transit requires --xyz')
    if min(args.iterations, args.eval_every) < 1 or args.envs < 32 or args.horizon < WINDOW+101:
        parser.error('Invalid rollout dimensions')
    version = TOUCH_VERSION if args.touch else TRANSIT_VERSION if args.transit else XYZ_VERSION if args.xyz else VERSION
    if args.wide:
        version = SUSTAIN_VERSION if args.sustain else WIDE_VERSION
    cfg = dict(version=version, base_sha256=digest(BASE), bank_sha256=digest(args.bank),
               observer_sha256=digest(args.observer), initial_sha256=digest(args.initial) if args.initial else None,
               weights=WEIGHTS, std=STD,
               device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')
                     if p.stem.startswith(('residual_', 'compliant_'))},
               **{k:str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    args.output.mkdir(exist_ok=True, parents=True)
    with record_run(args.output, cfg, BASE):
        write_json(args.output/'config.json', cfg)
        train(args, cfg)
