"""Offline produce PPO with faster execution and overlapping tray observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

from . import produce_ppo as ppo
from . import produce_toss as toss

AFTER_SWING = 123
TRAY_CHECKS = 25
MAX_SPEED = 5.0  # rad/s, seven arm joints
CHECKPOINT = ppo.DEFAULT_OUT/'long.pt'


class TrayFailure(Exception):
    """Failure attributed to the preceding throw during a new pick."""


class SpeedLimit(Exception):
    pass


class FastPPO(ppo.ProducePPO):
    follow_steps = 1

    def __init__(self):
        super().__init__()
        self.monitor = None
        self.speeds = np.empty((10, len(self.vel)))
        self.peak = 0.
        self.pending = None

    def pick_steps(self, name, action):
        # Start closing ten ticks earlier, while the gripper is still descending.
        return super().pick_steps(name, action) + [-9, -12, -11, 10]

    def align_steps(self, name, action):
        return super().align_steps(name, action) - (7 if name == 'carrot' else 10)

    def throw_start(self, name, reverse, action):
        ready = super().throw_start(name, reverse, action)
        if name == 'carrot' and reverse:
            # Reduce rolling to the far edge after the higher of the two tosses.
            ready[1:] += [.020, -.010]
        return ready

    def move(self, phase, steps, start, goal, angle, theta, width, lead=0):
        last = self.ref.qpos[self.pos].copy()
        gain = {'descend': .2, 'lift': .36, 'align': 0.}[phase]
        tau = -self.m.actuator_biasprm[:7, 2]/self.m.actuator_gainprm[:7, 0]
        for label, command, gap in super().move(phase, steps, start, goal, angle, theta, width, lead):
            target = command+gain*tau*(command-last)/ppo.DT
            yield label, np.clip(target, *self.limits), gap
            last = command

    def handoff(self, name, q):
        transfer_start = self.d.time
        self.destination, self.high, self.angle = self.overhead(self.next_name)
        m, d = self.m, self.d
        kp = m.actuator_gainprm[:7, 0]
        tau = -m.actuator_biasprm[:7, 2]/kp
        dq = self.destination-q
        # Smooth velocity ramps with a constant-speed middle, capped at 4.6 rad/s.
        ramp = .30
        vmax = 1/(1-ramp)
        steps = max(34, int(np.ceil(np.max(np.abs(dq))*vmax/(4.6*ppo.DT))))
        duration = steps*ppo.DT
        acc = np.zeros(m.nv)
        torque = np.empty_like(acc)
        for i in range(1, steps+1):
            u = i/steps
            if ramp <= u <= 1-ramp:
                pos, vel, accel = vmax*(u-ramp/2), vmax, 0.
            else:
                x = min(u, 1-u)/ramp
                pos = vmax*ramp*(x**3-.5*x**4)
                vel = vmax*toss.smooth(x)
                accel = vmax*6*x*(1-x)/ramp
                if u > .5:
                    pos, accel = 1-pos, -accel
            # Feed forward velocity and inverse dynamics through the same PD actuators.
            vel /= duration
            acc[self.vel] = dq*accel/duration**2
            mujoco.mj_mulM(m, d, torque, acc)
            correction = (torque+d.qfrc_bias-d.qfrc_passive)[self.vel]/kp
            goal = q+dq*(pos+tau*vel)+correction
            yield 'transfer', np.clip(goal, *self.limits), .084
        for i in range(32):
            if i >= 2 and self.ready(name):
                break
            yield 'settle', self.destination, .084
        self.post = self.follow_steps + round((self.d.time-transfer_start)/ppo.DT)

    def ready(self, name):
        return (np.max(np.abs(self.d.qpos[self.pos]-self.destination)) <= .03
                and np.linalg.norm(self.d.site_xpos[self.tip]-self.high) <= .015
                and abs(np.diff(self.d.qpos[self.fingers]).item()+.084) <= .003
                and 'tray_base' in self.contacts(name)[0])

    def advance(self):
        # Sample every physics step, including transients between controller updates.
        for sample in self.speeds:
            mujoco.mj_step(self.m, self.d)
            sample[:] = self.d.qvel[self.vel]
            if self.monitor is not None:
                self.monitor.sample(self, sample)
        self.peak = max(self.peak, float(np.abs(self.speeds).max()))
        if self.peak > MAX_SPEED:
            raise SpeedLimit

    def tick(self, q, gap):
        super().tick(q, gap)
        if self.pending is None:
            return
        row = self.pending
        n = row['name']
        row['observed'] += 1
        k = row['observed']
        # Table.cycle still checks robot collisions during the new pick.
        contacts, _ = self.contacts(n, check_robot=False)
        if any(not x.startswith('tray_') for x in contacts):
            raise TrayFailure('bounce')
        if k > AFTER_SWING-TRAY_CHECKS and not toss.contained(*self.bounds(n)):
            raise TrayFailure('outside')
        if k == AFTER_SWING:
            if 'tray_base' not in contacts:
                raise TrayFailure('unsupported')
            row['end'] = self.d.body(n).xpos.tolist()
            row['verified_s'] = round(self.d.time-self.start_clock, 3)
            self.pending = None
            if not self.finishing:
                self.feed(n)


def run(t, weights, seed, count, *, selector=ppo.Agent):
    if count is not None and count < 1:
        raise ValueError('Expected a positive item count')
    t.reset(seed)
    t.start_clock = t.d.time
    t.first = True
    t.finishing = False
    t.home_tip = t.d.site_xpos[t.tip].copy()
    t.agent = selector(weights, seed+10971)
    t.next_name = t.agent.choose(t)
    t.pending = previous = None
    i = 0
    while count is None or i < count:
        i += 1
        name = t.next_name
        now = t.d.time
        t.peak = 0.
        try:
            row = t.cycle(name, ppo.PRIOR[name])
        except TrayFailure as fault:
            yield dict(previous, status=str(fault), end=t.d.body(previous['name']).xpos.tolist(),
                       drain=round(t.d.time-now, 3), peak=max(t.peak, previous['peak']))
            return
        except SpeedLimit:
            row = dict(name=name, status='speed', elapsed=round(t.d.time-now, 3))
        except ValueError as exc:
            if str(exc) != 'unreachable':
                raise
            row = dict(name=name, status='ik', elapsed=round(t.d.time-now, 3))
        del t.agent.trace[:-1]
        if previous:
            if t.pending is not None:
                previous['status'] = 'interrupted'
            yield previous
        row.update(seed=seed, index=i, peak=t.peak)
        if row['status'] != 'ok':
            yield row
            return
        assert t.pending is None and t.post <= AFTER_SWING-TRAY_CHECKS
        row.update(post=t.post, observed=t.post)
        t.pending = previous = row
    t.finishing = True
    now = t.d.time
    try:
        while t.pending is not None:
            t.tick(t.destination, .084)
            if t.frame:
                t.frame(t, name, 'finish')
            if t.contacts(name)[1]:
                raise TrayFailure('collision')
            joints = t.d.qpos[t.pos]
            if (joints < t.limits[0]).any() or (joints > t.limits[1]).any():
                raise TrayFailure('joint_limit')
    except TrayFailure as fault:
        row['status'] = str(fault)
    except SpeedLimit:
        row['status'] = 'speed'
    row.update(drain=round(t.d.time-now, 3), peak=t.peak)
    yield row


def summary(runs):
    stats = ppo.summary(runs)
    rows = [row for session in runs for row in session]
    gaps = [b['verified_s']-a['verified_s'] for session in runs
            for a, b in zip(session, session[1:]) if b['status'] == 'ok']
    stats.update(seconds=round(stats['seconds']+sum(r.get('drain', 0) for r in rows), 3),
                 peak=max(r['peak'] for r in rows),
                 verified_median=round(float(np.median(gaps)), 3) if gaps else None)
    return stats


def initialize(weights):
    global table, policy
    table, policy = FastPPO(), weights


def session(job):
    return list(run(table, policy, *job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--video', type=Path)
    mode.add_argument('--view', action='store_true')
    p.add_argument('--seed', type=int, default=123000)
    p.add_argument('--count', type=int, default=6)
    p.add_argument('--sessions', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('outputs/produce_fast_01'))
    args = p.parse_args()
    if min(args.count, args.sessions, args.workers) < 1 or args.seed < 0:
        p.error('Expected positive counts and nonnegative seed')
    weights = ppo.load(CHECKPOINT)
    if args.evaluate:
        args.out.mkdir(parents=True, exist_ok=True)
        jobs = [(args.seed+i, args.count) for i in range(args.sessions)]
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(weights,),
                                 mp_context=mp.get_context('spawn')) as pool:
            runs = list(pool.map(session, jobs))
        report = dict(summary=summary(runs), runs=runs, seed=args.seed, count=args.count,
                      model=str(CHECKPOINT))
        print(report['summary'])
        (args.out/f'fast_{args.seed}.json').write_text(json.dumps(report))
        return report['summary']['complete'] == args.sessions
    t = FastPPO()
    if args.video:
        return toss.video(weights, args.video, args.seed, args.count, table=t, rollout=run)
    if args.view:
        return toss.preview(weights, args.seed, False, table=t, rollout=run)
    for row in run(t, weights, args.seed, args.count):
        print(json.dumps(row), flush=True)
    return row['status'] == 'ok'


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
