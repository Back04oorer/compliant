"""Hierarchical PPO in the shared MuJoCo produce scene. No camera or robot API."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

from . import produce_toss as toss

NAMES = toss.NAMES
PRIOR = json.loads(Path(toss.__file__).with_suffix('.json').read_text())
DEFAULT_OUT = Path('outputs/produce_ppo_02')
# A masked categorical decision, then two independent Gaussian action heads.
SELECT, PICK, THROW = range(3)
DIMS = (3, 8, 5)
OBS = 3*5 + 3 + 3 + 7 + 7 + 1 + 3
SIGMA = .40
DT = .01


def pose(t, name):
    if hasattr(t, 'visual_pose'):
        return t.visual_pose(name)
    body = t.d.body(name)
    yaw = np.arctan2(body.xmat[3], body.xmat[0])
    bias = getattr(t, 'measurement_bias', None)
    if bias is not None:
        delta = bias[name]
        return body.xpos+delta[:3], yaw+delta[3]
    return body.xpos.copy(), yaw


def observe(t, target, mask):
    tip = t.d.site_xpos[t.tip]
    features = []
    for name in NAMES:
        xyz, a = pose(t, name)
        features.extend([(xyz[0]+.41)/.10, xyz[1]/.2, np.sin(a), np.cos(a),
                         np.linalg.norm(tip[:2]-xyz[:2])/.4])
    width = -np.diff(t.d.qpos[t.fingers]).item()
    return np.r_[features, mask, [float(n == target) for n in NAMES],
                 t.d.qpos[t.pos]-t.home, t.d.qvel[t.vel]*.25, width/.084,
                 (tip-[-.41, 0., .15])/.25].astype(np.float32)


class Agent:
    """Workers use NumPy inference with weights frozen for a whole rollout batch."""
    def __init__(self, weights, seed, explore=False):
        self.version = 2 if weights is None else weights['version']
        self.weights = None if weights is None else weights['nets']
        self.rng = np.random.default_rng(seed)
        self.explore = explore
        self.trace = []
        self.remaining = set(NAMES)

    def act(self, t, phase, target, mask=(True, True, True)):
        x = observe(t, target, mask)
        if self.weights is None:
            output = np.zeros(DIMS[phase])
        else:
            w1, b1, w2, b2, w3, b3 = self.weights[phase]
            output = w3 @ np.tanh(w2 @ np.tanh(w1 @ x + b1) + b2) + b3
        if phase == SELECT:
            logits = np.where(mask, output, -np.inf)
            prob = np.exp(logits-logits.max())
            prob /= prob.sum()
            action = self.rng.choice(3, p=prob) if self.explore or self.weights is None else np.argmax(prob)
        else:
            action = self.rng.normal(output, SIGMA) if self.explore else output
        self.trace.append([phase, x, action, 0.])
        return action if phase == SELECT else np.tanh(action)

    def choose(self, t, last=None):
        # Each group consumes all three items. Never select a prop still in the tray.
        if not self.remaining:
            self.remaining.update(NAMES)
        mask = [n in self.remaining and n != last for n in NAMES]
        name = NAMES[self.act(t, SELECT, last, mask)]
        distance = np.linalg.norm(t.d.site_xpos[t.tip, :2]-t.d.body(name).xpos[:2])
        if self.version == 1:
            self.trace[-1][3] = .20-.6*float(distance)
        else:
            # Reward a shorter transfer relative to the available alternatives.
            distances = self.trace[-1][1][4:15:5]*.4
            self.trace[-1][3] = 4.*float(np.mean(distances[mask])-distance)
        self.remaining.remove(name)
        return name


class ProducePPO(toss.Table):
    """Select a new goal during follow-through and arrive above it by tray verification."""
    follow_steps = 12

    def overhead(self, name):
        xyz, angle = pose(self, name)
        target = np.r_[xyz[:2], .171]
        yaw = (angle+np.pi/2) % np.pi-np.pi/2
        # Anchor redundant IK to the same branch. This scratch state never drives the arm.
        self.ref.qpos[:] = self.d.qpos
        self.ref.qpos[self.pos] = self.home
        for u in np.arange(1, 7)/6:
            q = self.solve((1-u)*self.home_tip+u*target, yaw*u)
        return q, target, yaw

    def transit(self, steps, phase):
        start = self.d.ctrl[:7].copy()
        self.destination, self.high, self.angle = self.overhead(self.next_name)
        for i in range(1, steps+1):
            yield phase, start+toss.smooth(i/steps)*(self.destination-start), .084

    def at_destination(self, row):
        row['next'] = self.next_name
        row['target_error'] = float(np.max(abs(self.d.qpos[self.pos]-self.destination)))
        row['tip_error'] = float(np.linalg.norm(self.d.site_xpos[self.tip]-self.high))
        row['timing'] = self.timing
        return row['target_error'] <= .03 and row['tip_error'] <= .015

    def move(self, phase, steps, start, goal, angle, theta, width, lead=0):
        # Solve every fourth control target, interpolate actuator commands at 100 Hz.
        q = self.ref.qpos[self.pos].copy()
        for i in range(0, steps, 4):
            stop = min(i+4, steps)
            u = toss.smooth(stop/steps)
            end = self.solve(start+u*(goal-start), angle+u*(theta-angle))
            for j in range(i+1, stop+1):
                gap = .084 if phase == 'descend' and j <= steps-lead else width
                yield phase, q+(end-q)*((j-i)/(stop-i)), gap
            q = end

    def pick_steps(self, name, action):
        return np.rint([46, 46, 48, 6]+action*[17, 16, 18, 6]).astype(int)

    def align_steps(self, name, action):
        return round(47+18*action)

    def throw_start(self, name, reverse, action):
        height = .212 if name == 'carrot' and reverse else .171
        return np.array([-.411, -.070, height+.014*action])

    def plan(self, name, params):
        agent = self.agent
        if self.first:
            yield from self.transit(58, 'approach')
            self.first = False
        dx, dy, dz, width, sweep, duration, onset = params
        xyz, yaw = pose(self, name)
        c, s = np.cos(yaw), np.sin(yaw)
        a = agent.act(self, PICK, name)
        scale = [.005, .002, .002, .0025] if agent.version == 1 else [.003, .0015, .0006, .0015]
        dx, dy, dz, width = np.array([dx, dy, dz, width])+a[:4]*scale
        center = xyz + [c*dx-s*dy, s*dx+c*dy, dz]
        down, close, lift, lead = self.pick_steps(name, a[4:])
        high, angle = self.high, self.angle
        self.ref.qpos[:] = self.d.qpos
        self.ref.qpos[self.pos] = self.destination
        yield from self.move('descend', down, high, center, angle, angle, width, lead)
        q = self.ref.qpos[self.pos].copy()
        for _ in range(close):
            yield 'close', q, width
        yield from self.move('lift', lift, center, high, angle, angle, width)
        self.timing = [int(x) for x in (down, close, lift, lead)]
        agent.trace[-1][3] = (140-down-close-lift)*.015
        b = agent.act(self, THROW, name)
        align = self.align_steps(name, b[0])
        if agent.version == 2:
            # Bound corrections to the reference toss, while retaining full timing control of alignment.
            b[1:] *= [.37, .48, .47, .48]
        sweep += .04*b[1]
        steps = round(100*duration+3*b[2])
        opening = round(100*onset+3*b[3])
        ready = self.throw_start(name, c < 0, b[4])
        self.timing += [align, steps, opening]
        yield from self.move('align', align, high, ready, angle, 0., width)
        base = self.ref.qpos[self.pos].copy()
        for i in range(1, steps+1):
            q = base.copy()
            q[0] += sweep*toss.smooth(i/steps)
            yield 'swing', q, .084 if i >= opening else width
        for _ in range(self.follow_steps):
            yield 'follow', q, .084
        agent.trace[-1][3] = (90-align-steps)*.015
        self.next_name = agent.choose(self, name)
        yield from self.handoff(name, q)

    def handoff(self, name, q):
        # Keep the same 123 ticks after the swing, including the final 25 tray checks.
        yield from self.transit(86, 'transfer')
        for _ in range(25):
            yield 'wait', self.destination, .084


def rollout(t, weights, seed, count, explore=False):
    t.reset(seed)
    t.first = True
    t.home_tip = t.d.site_xpos[t.tip].copy()
    t.agent = agent = Agent(weights, seed+10971, explore)
    t.next_name = agent.choose(t)
    for i in itertools.islice(itertools.count(), count):
        name = t.next_name
        start = len(agent.trace)-1
        now = t.d.time
        try:
            row = t.cycle(name, PRIOR[name])
        except ValueError as exc:
            if str(exc) != 'unreachable':
                raise
            row = dict(name=name, status='ik', elapsed=round(t.d.time-now, 3))
        passed = row['status'] == 'ok'
        # Landing belongs to the current toss, even if the next choice is already made.
        end = len(agent.trace)-1
        if end > start and agent.trace[end][0] == SELECT:
            end -= 1
        agent.trace[end][3] += .45 if passed else -2.5
        if not explore:
            # An unbounded viewer only needs the choice for the next pick.
            del agent.trace[:-1]
        yield dict(row, seed=seed, index=i+1)
        if not passed:
            return
        if count is None or i+1 < count:
            t.feed(name)


def initialize(reference=False):
    global env
    env = toss.Table() if reference else ProducePPO()


def reference_episode(job):
    seed, count = job
    return list(toss.session(env, PRIOR, seed, count))


def episode(job):
    weights, seed, count, explore = job
    rows = list(rollout(env, weights, seed, count, explore))
    trace = env.agent.trace
    if trace[-1][0] == SELECT:
        # The preselected item after the last toss has no observed return.
        trace.pop()
    return rows, trace if explore else None


def network(outputs):
    from torch import nn
    net = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                        nn.Linear(64, outputs))
    nn.init.orthogonal_(net[-1].weight, gain=.02)
    nn.init.zeros_(net[-1].bias)
    return net


def weights_of(actors, version=2):
    nets = [[p.detach().numpy().copy() for p in a.parameters()] for a in actors]
    return dict(version=version, nets=nets)


def distribution(phase, model, obs):
    import torch
    from torch.distributions import Categorical, Independent, Normal
    pred = model(obs)
    if phase == SELECT:
        return Categorical(logits=pred.masked_fill(obs[:, 15:18] == 0, -torch.inf))
    return Independent(Normal(pred, SIGMA), 1)


def advantages(rewards, values, lengths, gamma=.94, lam=.87):
    """Finite sessions end on failure or at their item budget. Never cross resets."""
    adv = np.zeros_like(values)
    end = 0
    for length in lengths:
        start, end = end, end+length
        next_value = tail = 0.
        for i in range(end-1, start-1, -1):
            delta = rewards[i]+gamma*next_value-values[i]
            adv[i] = tail = delta+gamma*lam*tail
            next_value = values[i]
    return adv


def update(actors, critics, optimizers, episodes):
    import torch
    traces = [trace for _, trace in episodes]
    phase, obs, actions, rewards = zip(*itertools.chain.from_iterable(traces))
    obs = torch.tensor(np.array(obs), dtype=torch.float32)
    indices = [np.flatnonzero(np.array(phase) == k) for k in range(3)]
    values = np.zeros(len(obs), np.float32)
    with torch.no_grad():
        for critic, idx in zip(critics, indices):
            values[idx] = critic(obs[idx]).flatten().numpy()
    adv = advantages(rewards, values, list(map(len, traces)))
    returns = torch.from_numpy(adv+values)
    stats = []
    for k, idx in enumerate(indices):
        if len(idx) < 2:
            continue
        x = obs[idx]
        a = torch.as_tensor(np.array([actions[i] for i in idx]),
                            dtype=torch.long if k == SELECT else torch.float32)
        raw = torch.from_numpy(adv[idx])
        norm = (raw-raw.mean())/(raw.std()+1e-6)
        with torch.no_grad():
            old = distribution(k, actors[k], x).log_prob(a)
        for epoch in range(5):
            dist = distribution(k, actors[k], x)
            ratio = (dist.log_prob(a)-old).exp()
            kl = (ratio-1-ratio.log()).mean().detach()
            if kl > .045:
                break
            clipped = ratio.clamp(.8, 1.2)
            policy_loss = -torch.minimum(ratio*norm, clipped*norm).mean()
            value_loss = (critics[k](x).flatten()-returns[idx]).square().mean()
            loss = policy_loss+.5*value_loss-.005*dist.entropy().mean()
            opt = optimizers[k]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actors[k].parameters(), .5)
            torch.nn.utils.clip_grad_norm_(critics[k].parameters(), 1.)
            opt.step()
        stats.append(dict(phase=k, kl=float(kl), epoch=epoch, loss=float(loss.detach())))
    return dict(losses=stats, reward=float(np.mean(rewards)), decisions=len(obs))


def summary(runs):
    rows = [row for run in runs for row in run]
    good = [row for row in rows if row['status']=='ok']
    steady = [r['elapsed'] for r in good if r['index'] > 1]
    return dict(sessions=len(runs), complete=sum(run[-1]['status']=='ok' for run in runs),
                passed=len(good), attempted=len(rows),
                seconds=round(sum(r['elapsed'] for r in rows), 3),
                median=float(np.median(steady)) if steady else None,
                per_type={n: [sum(r['name']==n for r in part) for part in (good, rows)] for n in NAMES})


def assess(pool, weights, seed, sessions, count):
    runs = [rows for rows, _ in pool.map(episode, [(weights, s, count, False)
                                                  for s in range(seed, seed+sessions)])]
    return dict(summary=summary(runs), runs=runs)


def train(pool, out, seed, updates, sessions, count, version=2, resume=None):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actors = [network(d) for d in DIMS]
    critics = [network(1) for _ in DIMS]
    opts = [torch.optim.Adam([dict(params=a.parameters(), lr=.0015),
                              dict(params=v.parameters(), lr=.003)]) for a, v in zip(actors, critics)]
    out.mkdir(exist_ok=True, parents=True)
    config = dict(version=version, seed=seed, updates=updates, sessions=sessions, count=count,
                  sigma=SIGMA, prior=PRIOR, mujoco=mujoco.__version__, torch=str(torch.__version__))
    best = None
    steps = decisions = first_update = 0
    previous = []
    if resume is not None:
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        if saved['config'] != config or resume.parent.resolve() != out.resolve():
            raise ValueError('Resume in the original directory with identical training options')
        first_update, steps, decisions = saved['update'], saved['steps'], saved['decisions']
        for group, key in ((actors, 'actors'), (critics, 'critics'), (opts, 'optimizers')):
            for item, state in zip(group, saved[key], strict=True):
                item.load_state_dict(state)
        previous = (out/'progress.jsonl').read_text().splitlines(keepends=True)[:first_update]
        if len(previous) != first_update or (previous and json.loads(previous[-1])['steps'] != steps):
            raise ValueError('Progress does not match checkpoint')
        for i in range(8, first_update, 8):
            stats = json.loads((out/f'val_{i:03}.json').read_text())['summary']
            rank = (stats['complete'], stats['passed'], -(stats['median'] or 100.))
            if best is None or rank > best:
                best = rank
                (out/'best.pt').write_bytes((out/f'ppo_{i:03}.pt').read_bytes())
    (out/'config.json').write_text(json.dumps(config, indent=2))
    with (out/'progress.jsonl').open('w') as log:
        log.writelines(previous)
        for i in range(first_update, updates+1):
            w = weights_of(actors, version)
            if i % 8 == 0 or i == updates:
                report = assess(pool, w, 82000, 16, 6)
                stats = report['summary']
                print('validation', i, stats, flush=True)
                (out/f'val_{i:03}.json').write_text(json.dumps(report))
                state = dict(config=config, update=i, steps=steps, decisions=decisions,
                             actors=[a.state_dict() for a in actors],
                             critics=[v.state_dict() for v in critics],
                             optimizers=[opt.state_dict() for opt in opts])
                torch.save(state, out/f'ppo_{i:03}.pt')
                rank = (stats['complete'], stats['passed'], -(stats['median'] or 100.))
                if i and (best is None or rank > best):
                    best = rank
                    torch.save(state, out/'best.pt')
            if i == updates:
                break
            first = seed+i*sessions
            batch = list(pool.map(episode, [(w, s, count, True) for s in range(first, first+sessions)]))
            stats = summary([r for r, _ in batch])
            metrics = update(actors, critics, opts, batch)
            steps += round(stats['seconds']/DT)
            decisions += metrics['decisions']
            log.write(json.dumps(dict(update=i+1, steps=steps, **stats, **metrics))+'\n')
            log.flush()
            print(i+1, steps, stats['passed'], stats['attempted'], stats['median'],
                  round(metrics['reward'], 3), flush=True)


def load(path):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['config']['prior'] != PRIOR:
        raise ValueError('Grasp prior changed since PPO training')
    actors = [network(d) for d in DIMS]
    for net, state in zip(actors, checkpoint['actors'], strict=True):
        net.load_state_dict(state)
    return weights_of(actors, checkpoint['config'].get('version', 1))


def selected_checkpoint(out, checkpoint):
    if checkpoint is not None:
        return checkpoint
    # Prefer the long-session validation winner, when that evaluation has run.
    return out/'long.pt' if (out/'long.pt').is_file() else out/'best.pt'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--reference', action='store_true', help='Run the original return-home CEM baseline')
    mode.add_argument('--video', type=Path)
    mode.add_argument('--view', action='store_true')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--resume', type=Path, help='Restore a training checkpoint and Adam states')
    p.add_argument('--seed', type=int)
    p.add_argument('--count', type=int, default=6)
    p.add_argument('--sessions', type=int, default=16)
    p.add_argument('--updates', type=int, default=56)
    p.add_argument('--version', type=int, choices=(1, 2), default=2, help='Training action ranges and reward')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    seed = args.seed if args.seed is not None else (74000 if args.train else 102000)
    if min(args.count, args.sessions, args.updates, args.workers) < 1 or seed < 0:
        p.error('Expected positive counts and nonnegative seed')
    if args.resume and not args.train:
        p.error('--resume requires --train')
    if args.train and args.checkpoint:
        p.error('Omit --checkpoint for training. Use --resume to restore optimizer state')
    if args.train or args.evaluate or args.reference:
        args.out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.reference,),
                                 mp_context=mp.get_context('spawn')) as pool:
            if args.train:
                if not args.resume and (args.out/'progress.jsonl').exists():
                    p.error('Training output already exists, choose a fresh --out')
                train(pool, args.out, seed, args.updates, args.sessions, args.count, args.version, args.resume)
            else:
                if args.reference:
                    runs = list(pool.map(reference_episode, [(seed+i, args.count) for i in range(args.sessions)]))
                    report = dict(summary=summary(runs), runs=runs)
                    label = 'reference'
                else:
                    checkpoint = selected_checkpoint(args.out, args.checkpoint)
                    report = assess(pool, load(checkpoint), seed, args.sessions, args.count)
                    label = checkpoint.stem
                report.update(seed=seed, count=args.count, model=label)
                print(report['summary'])
                (args.out/f'{label}_{seed}.json').write_text(json.dumps(report))
        return True
    weights = load(selected_checkpoint(args.out, args.checkpoint))
    t = ProducePPO()
    if args.video:
        return toss.video(weights, args.video, seed, args.count, table=t, rollout=rollout)
    if args.view:
        return toss.preview(weights, seed, False, table=t, rollout=rollout)
    for row in rollout(t, weights, seed, args.count):
        print(json.dumps(row), flush=True)
    return row['status']=='ok'


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
