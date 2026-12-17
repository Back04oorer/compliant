"""Eight-action produce policy for the offline NERO MuJoCo task."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from . import produce_fast as fast
from . import produce_ppo as ppo
from . import produce_servo as servo

OUT = Path('outputs/produce_direct_01')
FINAL = Path('outputs/produce_direct_02')
# The first seven channels are signed actuator efforts (N m), the last is jaw aperture.
UNITS = np.array([32., 29., 20., 12., 3., 4., 2.])
STD = np.array([.026]*7+[.016], np.float32)
PHASES = ('approach', 'descend', 'close', 'lift', 'align', 'swing', 'transfer')
TYPES = np.eye(3, dtype=np.float32)
STAGES = np.eye(7, dtype=np.float32)
OBS = 40


def observation(t, name, phase, age, goal, yaw, opened):
    """Proprioception, object class, task events and measured Cartesian errors."""
    d = t.d
    x = np.zeros(OBS, np.float32)
    x[:3] = TYPES[ppo.NAMES.index(name)]
    x[3:10] = STAGES[PHASES.index(phase)]
    tip = d.site_xpos[t.tip]
    bearing = np.arctan2(-tip[1], -tip[0])
    x[10:14] = (age/25., bearing, opened/15., float(opened > 0))
    x[14] = (t.width-.05)/.03
    x[15] = (d.qpos[t.fingers[0]]-d.qpos[t.fingers[1]]-.05)/.03
    x[16:23] = (d.qpos[t.pos]-t.home)*2
    x[23:30] = d.qvel[t.vel]*.6
    if phase != 'swing':
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[-c, -s, 0], [-s, c, 0], [0, 0, -1]])
        now = d.site_xmat[t.tip].reshape(3, 3)
        x[30:33] = (goal-tip)*8
        x[33:36] = np.cross(now.T, rot.T).sum(axis=0)
        x[36] = (np.hypot(*goal[:2])-np.hypot(*tip[:2]))*10
        x[37] = np.arctan2(-goal[1], -goal[0])-bearing
        x[38] = yaw
    x[39] = (tip[2]-.12)*10
    return x


def encode(t, target, gap):
    delta = target-t.d.qpos[t.pos]
    effort = (delta*t.kp-t.kd*t.d.qvel[t.vel])/UNITS
    aperture = 1.8 if gap == .084 else (gap-.05)/.025
    return np.append(effort, aperture).astype(np.float32)


def decode(t, action):
    # Convert commanded effort to the equivalent instantaneous PD setpoint.
    # Native damping is still active for all ten substeps. No IK or trajectory.
    effort = np.clip(action[:7], -1.5, 1.5)*UNITS
    target = t.d.qpos[t.pos]+(effort+t.kd*t.d.qvel[t.vel])/t.kp
    gap = float(np.clip(.05+.025*float(action[7]), .018, .084))
    return np.clip(target, *t.limits), gap


class Demonstrator(servo.Servo):
    """Offline labels only. The direct environment does not inherit this controller."""
    def feedback(self, goal, yaw, rate):
        self.label_goal, self.label_yaw = goal, yaw
        return super().feedback(goal, yaw, rate)

    def commands(self, name, params):
        prev = None
        opened = 0
        for phase, q, gap in super().commands(name, params):
            age = age+1 if prev == phase else 0
            prev = phase
            target = self.next_name if phase == 'transfer' else name
            x = observation(self, target, phase, age, self.label_goal, self.label_yaw, opened)
            y = encode(self, q, gap)
            self.samples.append((x, y))
            if phase == 'swing' and gap == .084:
                opened += 1
            if self.noise:
                perturbed = y+self.rand.normal(size=8)*STD*self.noise
                q, gap = decode(self, perturbed)
            yield phase, q, gap


def init_demo(weights):
    global teacher, selector
    teacher, selector = Demonstrator(), weights


def demonstrate(job):
    seed, count, noise = job
    teacher.samples = []
    teacher.noise = noise
    teacher.rand = np.random.default_rng(seed+990)
    rows = list(fast.run(teacher, selector, seed, count))
    return np.hstack([np.asarray(a) for a in zip(*teacher.samples)]), sum(r['status']=='ok' for r in rows)


def collect(args):
    jobs = [(args.seed+i, args.count, (0., 1., 2., 4.)[i%4]) for i in range(args.sessions)]
    with ProcessPoolExecutor(args.workers, initializer=init_demo, initargs=(ppo.load(fast.CHECKPOINT),),
                             mp_context=mp.get_context('spawn')) as pool:
        data, passed = zip(*pool.map(demonstrate, jobs))
    samples = np.vstack(data)
    np.save(args.out/'demos.npy', samples)
    print(dict(seed=args.seed, sessions=len(jobs), verified=sum(passed), examples=len(samples)), flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def predict(weights, x):
    def mlp(prefix, v, last):
        for i in range(0, last+1, 2):
            v = weights[f'{prefix}.{i}.weight']@v+weights[f'{prefix}.{i}.bias']
            if i != last:
                v = v/(1+np.exp(-np.clip(v, -50, 50)))
        return v
    return np.concatenate((mlp('arm', x, 6), mlp('jaw', x[:weights['jaw.0.weight'].shape[1]], 4)))


TORQUE = np.array([40., 35., 25., 16., 4., 5., 3.])
PENALTIES = ('balance', 'speed', 'acceleration', 'torque', 'time')


def costs(v, a, tau, focus=False):
    """Ten measured physics samples per action. TORQUE gives soft normalization scales."""
    speed = np.mean((v/3.6)**2, axis=0)
    effort = np.mean((tau/TORQUE)**2, axis=0)
    load = speed+.5*effort
    # Discourage concentrated loads. Absolute costs also charge unnecessary movement.
    balance = np.mean((load-load.mean())**2)
    excess = max(0., float(np.abs(v).max())-3.5)
    penalty = np.array([.09*balance, .02*speed.mean()+.09*excess**2,
                        .02*np.mean((a/48.)**2), .025*effort.mean(), .006])
    if focus:
        # Charge transients even when the average load over this tick is low.
        penalty[0] *= 1.5
        penalty[1] += .28*max(0., float(np.abs(v).max())-3.15)**2
        penalty[2] += .1*max(0., float(np.abs(a).max())/44.-1.)**2
        penalty[3] += .1*max(0., float(np.abs(tau/TORQUE).max())-.8)**2
    return penalty


class StepMonitor:
    def __init__(self):
        self.index = 0
        self.accel = np.empty((10, 7))
        self.torque = np.empty((10, 7))

    def sample(self, t, speed):
        self.accel[self.index] = t.d.qacc[t.vel]
        self.torque[self.index] = t.d.qfrc_actuator[t.vel]
        self.index = (self.index+1)%10


class Direct(fast.FastPPO):
    """Phase prompts for the task, all eight motor outputs from the network."""
    above = servo.Servo.above
    settled = servo.Servo.settled
    at_destination = servo.Servo.at_destination
    cutoff = .2

    def __init__(self):
        super().__init__()
        self.kp = self.m.actuator_gainprm[:7, 0]
        self.kd = -self.m.actuator_biasprm[:7, 2]
        self.explore = False
        self.focus = False

    def reset(self, seed):
        super().reset(seed)
        self.rand = np.random.default_rng(seed+8436)
        self.samples = []
        self.penalties = np.zeros(len(PENALTIES))

    def tick(self, q, gap):
        pending = self.pending
        super().tick(q, gap)
        if not self.explore:
            return
        # Credit delayed verification to the action that actually observes it.
        if pending is not None and self.pending is None:
            self.samples[-1][3] += 6.
        if self.finishing:
            return
        penalty = costs(self.speeds, self.monitor.accel, self.monitor.torque, self.focus)
        self.penalties += penalty
        self.samples[-1][3] -= float(penalty.sum())
        # Milestones from physical state, independent of predicted aperture.
        phase = self.samples[-1][0][3:10].argmax()
        if phase in (3, 4) and self.contacts(self.next_name)[0] == ppo.toss.FINGERS:
            height = self.d.body(self.next_name).xpos[2]
            self.samples[-1][3] += .018*min(1., max(0., (height-.03)/.12))
        if phase == 6:
            err = np.linalg.norm(self.d.site_xpos[self.tip]-self.high)
            self.samples[-1][3] -= .01*min(1., err/.25)

    def act(self, name, phase, age, goal, yaw, opened=0):
        x = observation(self, name, phase, age, goal, yaw, opened)
        mean = predict(self.actor, x)
        action = (mean+self.rand.standard_normal(8).astype(np.float32)*STD if self.explore else mean)
        if not self.explore:
            self.samples.clear()
        self.samples.append([x, action, mean, 0.])
        return decode(self, action)

    def commands(self, name, params):
        if self.first:
            self.above(name)
            for i in range(80):
                yield 'approach', *self.act(name, 'approach', i, self.high, self.angle)
                if self.settled():
                    break
            self.first = False
        xyz, yaw = ppo.pose(self, name)
        dx, dy, dz = params[:3]
        c, s = np.cos(yaw), np.sin(yaw)
        center = xyz+[c*dx-s*dy, s*dx+c*dy, dz]
        center[1] = max(center[1], -.179)
        ready = self.throw_start(name, c < 0, 0.)
        for phase, ticks, goal, theta in [('descend', 23, center, self.angle),
                                          ('close', 28, center, self.angle),
                                          ('lift', 25, self.high, self.angle),
                                          ('align', 29, ready, 0.)]:
            for i in range(ticks):
                yield phase, *self.act(name, phase, i, goal, theta)
        opened = 0
        for k in range(70):
            q, gap = self.act(name, 'swing', k, None, None, opened)
            if opened or gap == .084:
                opened += 1
            yield 'swing', q, gap
            if opened >= 22:
                break
        self.timing = [23, 28, 25, None, 29, k+1, k+2-opened if opened else None]
        self.next_name = self.agent.choose(self, name)
        self.above(self.next_name)
        for i in range(80):
            yield 'transfer', *self.act(self.next_name, 'transfer', i, self.high, self.angle)
            if self.settled() and 'tray_base' in self.contacts(name)[0]:
                break
        self.post = i+1


def initialize(weights, focus=False):
    global env, selector
    env, selector = Direct(), weights
    env.focus = focus


def episode(job):
    actor, seed, count, explore = job
    env.actor = actor
    env.explore = explore
    env.monitor = StepMonitor() if explore else servo.JointStats()
    rows = list(fast.run(env, selector, seed, count))
    if explore:
        if rows[-1]['status'] != 'ok':
            env.samples[-1][3] -= 7.
        batch = np.array([np.concatenate((x, a, m, [r])) for x, a, m, r in env.samples], np.float32)
        return rows, batch, env.penalties
    return rows, env.monitor.result()


def assess(pool, actor, seed, sessions, count):
    jobs = [(actor, i, count, False) for i in range(seed, seed+sessions)]
    runs, stats = zip(*pool.map(episode, jobs))
    return dict(seed=seed, count=count, summary=fast.summary(runs), runs=runs,
                joints=servo.joint_summary(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--collect', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--video', type=Path)
    mode.add_argument('--view', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--count', type=int, default=6)
    p.add_argument('--sessions', type=int, default=12)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--seed', type=int, default=260000)
    args = p.parse_args()
    if min(args.count, args.sessions, args.workers) < 1 or args.seed < 0:
        p.error('Positive counts and nonnegative seed required')
    if args.out is None:
        args.out = OUT if args.collect else FINAL
    args.out.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect(args)
        return True
    selected = args.out/'selected.npz'
    checkpoint = args.checkpoint or (selected if selected.exists() else args.out/'best.npz')
    actor = load(checkpoint)
    weights = ppo.load(fast.CHECKPOINT)
    if args.evaluate:
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(weights,),
                                 mp_context=mp.get_context('spawn')) as pool:
            result = assess(pool, actor, args.seed, args.sessions, args.count)
        print(result['summary'])
        (args.out/f'{checkpoint.stem}_{args.seed}.json').write_text(json.dumps(result))
        return result['summary']['complete'] == args.sessions
    t = Direct()
    t.actor = actor
    if args.video:
        return ppo.toss.video(weights, args.video, args.seed, args.count, table=t, rollout=fast.run)
    if args.view:
        return ppo.toss.preview(weights, args.seed, False, table=t, rollout=fast.run)
    for row in fast.run(t, weights, args.seed, args.count):
        print(json.dumps(row), flush=True)
    return row['status'] == 'ok'


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
