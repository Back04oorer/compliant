"""Reactive produce control in MuJoCo. No path generation or IK targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

from . import produce_ppo as ppo
from . import produce_fast as fast


class Servo(fast.FastPPO):
    rate = 28.
    brake = 1.75
    cap = 3.6
    share = .37
    accel = 48.
    cutoff = .2
    friction = .85
    weights = np.array([.48, 1., 1., 1., 1., .6, 1.])
    opening = dict(banana=.44, carrot=.385, lemon=.52)
    speed = dict(banana=2.65, carrot=2.62, lemon=1.45)
    tray_side_y = -.179

    def __init__(self):
        super().__init__()
        self.acc = np.zeros(self.m.nv)
        self.torque = np.zeros(self.m.nv)
        self.kp = self.m.actuator_gainprm[:7, 0]
        self.kd = -self.m.actuator_biasprm[:7, 2]
        self.loss = self.m.dof_frictionloss[self.vel]
        self.ridge = np.eye(6)*1e-5

    def motor(self, acc):
        m, d = self.m, self.d
        q, v = d.qpos[self.pos], d.qvel[self.vel]
        # Reduce outward acceleration near the joint stops.
        lo, hi = self.limits
        lower = np.maximum(-self.cap, (lo+.012-q)*19)
        upper = np.minimum(self.cap, (hi-.012-q)*19)
        acc = np.clip(acc, (lower-v)*70, (upper-v)*70)
        # Scale all seven components together to preserve coordination.
        acc /= max(1., np.max(abs(acc))/self.accel)
        self.acc[self.vel] = acc
        mujoco.mj_mulM(m, d, self.torque, self.acc)
        tau = (self.torque+d.qfrc_bias-d.qfrc_passive)[self.vel]
        tau += self.friction*self.loss*np.tanh((v+.01*acc)*30)
        command = q+(tau+self.kd*v)/self.kp
        return np.clip(command, lo, hi)

    def feedback(self, goal, yaw, rate):
        d = self.d
        q, v = d.qpos[self.pos], d.qvel[self.vel]
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[-c, -s, 0], [-s, c, 0], [0, 0, -1]])
        now = d.site_xmat[self.tip].reshape(3, 3)
        err = np.empty(6)
        # Instantaneous radial and tangential error, with no future poses.
        err[2] = goal[2]-d.site_xpos[self.tip, 2]
        x, y = d.site_xpos[self.tip, :2]
        radius = max(1e-6, np.hypot(x, y))
        radial = (np.hypot(*goal[:2])-radius)/radius
        angular = np.arctan2(x*goal[1]-y*goal[0], x*goal[0]+y*goal[1])
        err[:2] = [x*radial-y*angular, y*radial+x*angular]
        err[3:] = .5*np.cross(now.T, rot.T).sum(axis=0)
        mujoco.mj_jacSite(self.m, d, self.jac[:3], self.jac[3:], self.tip)
        j = self.jac[:, self.vel]
        # Weighted task-space feedback with a secondary posture spring.
        # Lower J1/J6 mobility lets J3 share lateral motion.
        a = -self.brake*rate*v
        a -= 80*q*np.array([1., 0., .55, 0., .25, .4, 0.])
        wjt = self.weights[:, None]*j.T
        wrench = np.linalg.solve(j@wjt+self.ridge, rate**2*err-self.brake*rate*(j@v)-j@a)
        acc = a+wjt@wrench
        spring = acc+self.brake*rate*v
        acc = spring/max(1., np.max(abs(spring))/(self.brake*rate*self.cap))-self.brake*rate*v
        return self.motor(acc)

    def above(self, name):
        xyz, yaw = ppo.pose(self, name)
        self.high = np.array([*xyz[:2], .171])
        self.angle = (yaw+np.pi/2) % np.pi-np.pi/2

    def settled(self):
        d = self.d
        delta = np.linalg.norm(d.site_xpos[self.tip]-self.high)
        return (delta < .006 and np.max(abs(d.qvel[self.vel])) < self.cutoff
                and np.max(abs(d.ctrl[:7]-d.qpos[self.pos])) <= .03)

    def at_destination(self, row):
        row.update(next=self.next_name, timing=self.timing,
                   target_error=float(np.max(abs(self.d.ctrl[:7]-self.d.qpos[self.pos]))),
                   tip_error=float(np.linalg.norm(self.d.site_xpos[self.tip]-self.high)))
        self.destination = self.d.qpos[self.pos].copy()
        return row['target_error'] <= .03 and row['tip_error'] <= .015

    def commands(self, name, params):
        """Compute only the next 10 ms command from the live simulation state."""
        if self.first:
            self.above(name)
            for _ in range(80):
                yield 'approach', self.feedback(self.high, self.angle, self.rate), .084
                if self.settled():
                    break
            self.first = False
        dx, dy, dz, width = params[:4]
        xyz, yaw = ppo.pose(self, name)
        c, s = np.cos(yaw), np.sin(yaw)
        a = self.agent.act(self, ppo.PICK, name)
        dx, dy, dz, width = np.array([dx, dy, dz, width])+a[:4]*[.003, .0015, .0006, .0015]
        center = xyz + [c*dx-s*dy, s*dx+c*dy, dz]
        # Keep the gripper housing clear of the north tray wall.
        center[1] = max(center[1], self.tray_side_y)
        down, close, lift, lead = self.pick_steps(name, a[4:])
        close += 6
        for i in range(down+close):
            phase = 'descend' if i < down else 'close'
            gap = .084 if i < down-lead else width
            yield phase, self.feedback(center, self.angle, 16), gap
        for _ in range(lift):
            yield 'lift', self.feedback(self.high, self.angle, 16), width
        b = self.agent.act(self, ppo.THROW, name)
        align = self.align_steps(name, b[0])+3
        ready = self.throw_start(name, c < 0, b[4]*.48)
        for _ in range(align):
            yield 'align', self.feedback(ready, 0., 16), width
        velocity = self.speed[name] + .06*b[1] - .08*b[2]
        threshold = self.opening[name]+.035*b[3]
        # Velocity feedback during the toss. Open on measured azimuth.
        fraction = self.share
        drive = velocity*np.array([1-.62*fraction, 0, fraction, 0, -.42*fraction, .35*fraction, 0])
        if name == 'lemon':
            # J2, J4 and J7 reduce lateral roll after landing.
            drive += .75*np.array([0., .6, 0., -1., 0., 0., .4])
        opened = 0
        for k in range(70):
            x, y = self.d.site_xpos[self.tip, :2]
            if opened or np.arctan2(-y, -x) >= threshold:
                opened += 1
            v = self.d.qvel[self.vel]
            acc = 18*(drive-v) if opened <= 19 else -30*v
            yield 'swing', self.motor(acc), (.084 if opened else width)
            if opened >= 22:
                break
        self.timing = [int(x) for x in (down, close, lift, lead, align, k+1, k+2-opened)]
        self.next_name = self.agent.choose(self, name)
        self.above(self.next_name)
        for i in range(80):
            yield 'transfer', self.feedback(self.high, self.angle, self.rate), .084
            if self.settled() and 'tray_base' in self.contacts(name)[0]:
                break
        self.post = i+1


class JointStats:
    """Accumulate at 1 kHz in bounded memory, including the final observation."""
    def __init__(self):
        self.buffer = np.empty((4096, 3, 7))
        self.used = self.count = 0
        self.peak = np.zeros((3, 7))
        self.squares = np.zeros((3, 7))
        self.high = np.zeros(7, dtype=int)

    def sample(self, t, speed):
        data = self.buffer[self.used]
        data[0] = speed
        data[1] = t.d.qacc[t.vel]
        data[2] = t.d.qfrc_actuator[t.vel]
        self.used += 1
        if self.used == len(self.buffer):
            self.flush()

    def flush(self):
        if not self.used:
            return
        data = np.abs(self.buffer[:self.used])
        self.peak = np.maximum(self.peak, data.max(axis=0))
        self.squares += (data*data).sum(axis=0)
        self.high += (data[:, 0] > 4.).sum(axis=0)
        self.count += self.used
        self.used = 0

    def result(self):
        self.flush()
        return dict(samples=self.count, peak=self.peak.tolist(),
                    squares=self.squares.tolist(), above_4_ms=self.high.tolist())


def joint_summary(stats):
    count = sum(s['samples'] for s in stats)
    peak = np.max([s['peak'] for s in stats], axis=0)
    rms = np.sqrt(np.sum([s['squares'] for s in stats], axis=0)/count)
    report = dict(samples=count, above_4_ms=np.sum([s['above_4_ms'] for s in stats], axis=0).tolist())
    for i, metric in enumerate(('speed_rad_s', 'accel_rad_s2', 'torque_Nm')):
        report[metric] = dict(peak=peak[i].tolist(), rms=rms[i].tolist())
    return report


def initialize(weights, baseline):
    global table, policy
    table = fast.FastPPO() if baseline else Servo()
    policy = weights


def session(job):
    table.monitor = JointStats()
    rows = list(fast.run(table, policy, *job))
    return rows, table.monitor.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--video', type=Path)
    mode.add_argument('--view', action='store_true')
    parser.add_argument('--baseline', action='store_true', help='Audit the old planned controller only')
    parser.add_argument('--seed', type=int, default=235000)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--sessions', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('outputs/produce_servo_01'))
    args = parser.parse_args()
    if min(args.count, args.sessions, args.workers) < 1 or args.seed < 0:
        parser.error('Expected positive counts and nonnegative seed')
    if args.baseline and not args.evaluate:
        parser.error('--baseline requires --evaluate')
    weights = ppo.load(fast.CHECKPOINT)
    if args.evaluate:
        jobs = [(args.seed+i, args.count) for i in range(args.sessions)]
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(weights, args.baseline),
                                 mp_context=mp.get_context('spawn')) as pool:
            runs, stats = zip(*pool.map(session, jobs))
        label = 'baseline' if args.baseline else 'servo'
        report = dict(summary=fast.summary(runs), joints=joint_summary(stats), runs=runs,
                      seed=args.seed, count=args.count, model=str(fast.CHECKPOINT), controller=label)
        print(report['summary'])
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/f'{label}_{args.seed}.json').write_text(json.dumps(report))
        return report['summary']['complete'] == args.sessions
    t = Servo()
    if args.video:
        return ppo.toss.video(weights, args.video, args.seed, args.count, table=t, rollout=fast.run)
    if args.view:
        return ppo.toss.preview(weights, args.seed, False, table=t, rollout=fast.run)
    for row in fast.run(t, weights, args.seed, args.count):
        print(json.dumps(row), flush=True)
    return row['status'] == 'ok'


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
