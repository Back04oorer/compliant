"""Offline single-prop upward toss. 100 Hz direct actor with a PPO swing adapter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

from . import produce_direct as direct, produce_fast as fast, produce_layout as layout
from . import produce_ppo as ppo, produce_toss as toss

BASE = Path('outputs/produce_dr_01/long.npz')
OUT = Path('outputs/produce_arc_01')
RISE = .05
NOISE = np.array([.045, .105, .04, .075, .022, .034, .022, .048])
# Initial bias from nominal single-object swing trials, before policy optimization.
# The two root orientations have different align heights and release delays.
START = np.array([15, 13, 16, 30])
SCALE = np.array([.35, .7, .25, .5, .12, .20, .12, .35])


def initial():
    w = np.zeros((4, 4, 8))
    w[:, 1:3, 1] = -np.array([1.16, 1.27, 1.14, 1.28])[:, None]
    w[:, 1:3, 3] = w[:, 1:3, 1]*.5
    return w


class Single:
    def __init__(self, name, seed):
        self.name = name
        self.trace = []

    def choose(self, table, last=None):
        return self.name


class FlightCheck(direct.StepMonitor):
    """Audit gripper recontact between control updates on the 1 ms physics grid."""
    def __init__(self):
        super().__init__()
        self.active = self.recontact = False
        self.free_ms = 0

    def sample(self, t, speed):
        super().sample(t, speed)
        if not self.active:
            return
        contacts, _ = t.contacts(t.target, check_robot=False)
        if not contacts:
            self.free_ms += 1
        elif contacts & toss.FINGERS:
            # Reject contact after sustained separation. MuJoCo contact forces can
            # briefly vanish for 1-3 integration steps as the jaw servo opens.
            self.recontact |= self.free_ms >= 5
            self.free_ms = 0
        else:
            self.active = False


class Arc(direct.Direct):
    def __init__(self):
        super().__init__()
        self.actor = direct.load(BASE)
        self.record = None

    def place(self, name):
        if name == self.target:
            self.placements[name] = layout.sample(self.rng, name, {})
            return super().place(name)
        # Only the selected prop is on the table. Park the other meshes off scene.
        j = self.d.joint(name+'_free')
        j.qpos[:3] = [3.+ppo.NAMES.index(name), 2., -2.]
        j.qvel[:] = 0.

    def reset(self, seed):
        super().reset(seed)
        self.released = self.landed = False
        self.rise = self.launch = self.cost = 0.
        self.path = []
        self.batch = []
        self.frame = self.observe_flight
        self.monitor = direct.StepMonitor() if self.learning else FlightCheck()
        self.swing_started = False

    def above(self, name):
        if self.first:
            super().above(name)
            self.group = {'banana': 0, 'carrot': 1+int(np.cos(ppo.pose(self, name)[1]) < 0),
                          'lemon': 3}[name]
        else:
            # With no next object yet, the transfer observation points to standby.
            self.high = np.array([-.41, -.015, .171])
            self.angle = 0.

    def act(self, name, phase, age, goal, yaw, opened=0):
        x = direct.observation(self, name, phase, age, goal, yaw, opened)
        action = direct.predict(self.actor, x).astype(float)
        if phase == 'swing':
            if not self.swing_started and not self.learning:
                self.monitor.active = True
            self.swing_started = True
            # Linear head on binned swing age and prop class, jointly updates all
            # seven efforts and aperture. The closed-loop base stays active.
            slot = (age-int(START[self.group]))//5+1
            if 0 <= slot < 4:
                mean = self.head[self.group, slot]
                change = mean
                if self.learning:
                    change = mean + self.rand.standard_normal(8)*NOISE
                    self.batch.append((self.group, slot, change))
                action += change
        return direct.decode(self, action)

    def observe_flight(self, table, name, phase):
        if phase in ('swing', 'transfer'):
            self.cost += direct.costs(self.speeds, self.monitor.accel, self.monitor.torque).sum()
            contacts, _ = self.contacts(name)
            com = self.d.body(name).xipos.copy()
            if not self.released and not contacts and self.width > self.closed + .001:
                self.released = True
                self.launch = self.d.joint(name+'_free').qvel[2].item()
            if self.released and not self.landed:
                if contacts:
                    self.landed = True
                else:
                    self.path.append(com)
                    self.rise = max(self.rise, float(com[2]-self.path[0][2]))
        else:
            self.closed = self.width
        if self.record is not None:
            self.record(self, name, phase)

    def trial(self, name, seed, head, learning=False):
        self.target, self.head, self.learning = name, head, learning
        row, = fast.run(self, name, seed, 1, selector=Single)
        if not learning and self.monitor.recontact and row['status'] == 'ok':
            row['status'] = 'recontact_ms'
        success = row['status'] == 'ok'
        row.update(rise_m=self.rise, vz=self.launch, arc=bool(success and self.rise >= RISE))
        row.pop('next', None)  # The sole request ends at standby, no next target.
        reward = (4.*success + 3.*min(1., self.rise/.08) + 1.*row['arc']
                  + .6*min(1., max(0., self.launch)) - .19*self.cost
                  - .35*max(0., self.peak-4.)**2)
        if row['status'] in ('speed', 'collision', 'recontact', 'joint_limit'):
            reward -= 2.
        return row, self.batch, reward


def setup():
    global env
    env = Arc()


def sample(job):
    return env.trial(*job)


def evaluate(pool, head, seed, count):
    jobs = [(n, seed+i, head) for i in range(count) for n in ppo.NAMES]
    return [row for row, _, _ in pool.map(sample, jobs)]


def summary(rows):
    return {n: dict(total=len(r), tray=sum(x['status']=='ok' for x in r),
                    arc=sum(x['arc'] for x in r),
                    rise_mm=round(float(np.median([x['rise_m'] for x in r]))*1000, 1))
            for n in ppo.NAMES if (r := [x for x in rows if x['name']==n])}


def train(pool, args):
    import torch
    torch.set_num_threads(1)
    prior = torch.tensor(initial())
    scale = torch.tensor(SCALE)
    noise = torch.tensor(NOISE)
    theta = torch.nn.Parameter(torch.zeros_like(prior))
    opt = torch.optim.Adam([theta], lr=.009)
    best = (-1, -1)
    head = initial()
    for step in range(args.steps+1):
        if step % 5 == 0 or step == args.steps:
            val = evaluate(pool, head, 506000, 12)
            print(step, summary(val), flush=True)
            score = (sum(r['arc'] for r in val), sum(r['status']=='ok' for r in val))
            if score > best:
                best = score
                np.savez(args.out/'selected.npz', head=head, step=step)
        if step == args.steps:
            break
        jobs = [(n, 501000+step*16+i, head, True) for i in range(12) for n in ppo.NAMES]
        episodes = list(pool.map(sample, jobs))
        data = [(g, s, a, reward) for _, batch, reward in episodes for g, s, a in batch]
        g, s, action, adv = [torch.as_tensor(np.array(col)) for col in zip(*data)]
        # Empirical return baseline within each class and orientation.
        for group in g.unique():
            mask = g == group
            adv[mask] = (adv[mask]-adv[mask].mean())/adv[mask].std(unbiased=False).clamp_min(.5)
        old = torch.tensor(head)[g, s]
        for _ in range(4):
            mean = (prior + scale*theta)[g, s]
            logratio = .5*(((action-old)/noise).square()-((action-mean)/noise).square()).sum(1)
            ratio = logratio.exp()
            loss = -torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 1.)
            opt.step()
        head = (prior+scale*theta.detach()).numpy()
    np.savez(args.out/'last.npz', head=head, step=args.steps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--count', type=int, default=30)
    p.add_argument('--seed', type=int, default=510000)
    args = p.parse_args()
    if min(args.count, args.workers) < 1 or args.steps < 0 or args.seed < 0:
        p.error('Positive trial count and workers, nonnegative steps and seed required')
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'), initializer=setup) as pool:
        if args.steps:
            train(pool, args)
        head = np.load(args.out/'selected.npz')['head']
        for tag, w in [('base', np.zeros_like(head)), ('arc', head)]:
            rows = evaluate(pool, w, args.seed, args.count)
            print(tag, summary(rows), flush=True)
            (args.out/f'{tag}_{args.seed}.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
