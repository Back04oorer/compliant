"""Seeded dynamics, command timing and pose uncertainty for the direct produce PPO."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import multiprocessing as mp

import mujoco
import numpy as np

from . import produce_direct as direct
from . import produce_fast as fast
from . import produce_ppo as ppo
from . import produce_servo as servo

OUT = Path('outputs/produce_dr_01')
BASE = direct.FINAL/'selected.npz'
GROUPS = ('props', 'arm', 'grip', 'timing', 'vision')
FIELDS = ('body_mass', 'body_inertia', 'geom_friction', 'dof_damping', 'dof_frictionloss',
          'dof_armature', 'actuator_gainprm', 'actuator_biasprm')


class Randomized(direct.Direct):
    def __init__(self):
        super().__init__()
        self.original = {key: getattr(self.m, key).copy() for key in FIELDS}
        # The decoder has nominal gains. Never reveal randomized plant gains to the policy.
        self.kp = self.kp.copy()
        self.strength = 1.
        self.groups = GROUPS
        self.finger_geom = [self.m.geom(g).id for g in ('gripper_link1', 'gripper_link2')]
        self.surface = np.flatnonzero(self.m.geom_contype == 1)

    def reset(self, seed):
        m = self.m
        for key, values in self.original.items():
            getattr(m, key)[:] = values
        self.domain_seed = seed
        self.refills = dict.fromkeys(ppo.NAMES, 0)
        self.measurement_bias = {}
        self.delays = np.zeros(10, dtype=int)
        self.timing_rng = np.random.default_rng([seed, 4242])
        self.profile = {'strength': self.strength, 'groups': list(self.groups)}
        # Independent streams keep draws paired across ablations, layouts and policies.
        def factors(group, key, spread, n=1):
            rng = np.random.default_rng([seed, 817, len(self.profile)])
            a = self.strength if group in self.groups else 0.
            result = 1+rng.uniform(-spread, spread, n)*a
            self.profile[key] = result.tolist()
            return result

        mass = factors('props', 'mass', .30, 3)
        friction = factors('props', 'object_friction', .25, 3)
        for i, name in enumerate(ppo.NAMES):
            body = m.body(name).id
            m.body_mass[body] *= mass[i]
            m.body_inertia[body] *= mass[i]
            m.geom_friction[list(self.parts[name])] *= friction[i]
        # MuJoCo also mixes friction with the surface and the pads.
        m.geom_friction[self.surface] *= factors('props', 'surface_friction', .20)
        m.geom_friction[self.finger_geom] *= factors('grip', 'pad_friction', .20)
        for field, variation in [('dof_damping', .25), ('dof_frictionloss', .15), ('dof_armature', .08)]:
            getattr(m, field)[self.vel] *= factors('arm', field, variation, 7)
        arm = factors('arm', 'arm_gain', .06, 7)
        grip = factors('grip', 'jaw_gain', .12)
        gain = np.r_[arm, grip, grip]
        m.actuator_gainprm[:, 0] *= gain
        m.actuator_biasprm[:, 1] *= gain
        m.actuator_biasprm[:, 2] *= gain
        m.actuator_biasprm[:7, 2] *= factors('arm', 'arm_response', .025, 7)
        m.actuator_biasprm[7:, 2] *= factors('grip', 'jaw_response', .22)
        self.jaw_step = .0016*factors('grip', 'jaw_rate', .15)[0]
        self.delay = (self.strength*self.timing_rng.uniform(0., 5.) if 'timing' in self.groups else 0.)
        self.profile['delay_ms'] = self.delay
        mujoco.mj_setConst(m, self.d)
        super().reset(seed)
        self.previous = self.d.ctrl.copy()

    def place(self, name):
        super().place(name)
        rng = np.random.default_rng([self.domain_seed, 1197, ppo.NAMES.index(name), self.refills[name]])
        self.refills[name] += 1
        scale = self.strength if 'vision' in self.groups else 0.
        self.measurement_bias[name] = rng.uniform(-1, 1, 4)*[.003, .003, .0015, np.deg2rad(3)]*scale

    def tick(self, q, gap):
        super().tick(q, gap)
        if not self.explore or self.finishing:
            return
        x = self.samples[-1][0]
        if x[8] and 0. < x[12] <= 10/15:
            # Dense release credit for moving the actual prop past the near rim.
            y = self.d.body(self.next_name).xpos[1]
            self.samples[-1][3] += .10*float(np.clip((-y-.22)/.09, -1., 1.))

    def at_destination(self, row):
        ok = super().at_destination(row)
        row['sensed_error'] = row['tip_error']
        # The policy uses noisy poses, but evaluation measures the true next object.
        truth = self.d.body(self.next_name).xpos.copy()
        truth[2] = .171
        row['tip_error'] = float(np.linalg.norm(self.d.site_xpos[self.tip]-truth))
        return ok and row['tip_error'] <= .015

    def advance(self):
        # 100 Hz policy, variable packet arrival time on the 1 ms physics grid.
        jitter = self.timing_rng.uniform(-1., 1.)*self.strength if 'timing' in self.groups else 0.
        lag = int(np.clip(round(self.delay+jitter), 0, 9))
        self.delays[lag] += 1
        command = self.d.ctrl.copy()
        if lag:
            self.d.ctrl[:] = self.previous
        for i, sample in enumerate(self.speeds):
            if i == lag:
                self.d.ctrl[:] = command
            mujoco.mj_step(self.m, self.d)
            sample[:] = self.d.qvel[self.vel]
            if self.monitor is not None:
                self.monitor.sample(self, sample)
        self.previous = command
        self.peak = max(self.peak, float(np.abs(self.speeds).max()))
        if self.peak > fast.MAX_SPEED:
            raise fast.SpeedLimit


def initialize(weights, focus=True):
    direct.env, direct.selector = Randomized(), weights
    direct.env.focus = focus


def training_strength(step, i):
    # Nominal anchor, regular perturbations and more extreme combinations.
    if (step+i)%8 == 0:
        return 0.
    return min(1., .50+step/48)*(1.5 if (step+i)%2 else 1.)


def episode(job):
    actor, seed, count, explore, strength, groups = job
    t = direct.env
    t.strength, t.groups = strength, groups
    result = direct.episode((actor, seed, count, explore))
    if explore:
        return result
    rows, stats = result
    return rows, stats, dict(t.profile, seed=seed, lag_counts=t.delays.tolist())


def evaluate(pool, actor, seed, sessions, count, strength=1., groups=GROUPS):
    jobs = [(actor, seed+i, count, False, strength, groups) for i in range(sessions)]
    runs, stats, domains = zip(*pool.map(episode, jobs))
    summary = fast.summary(runs)
    summary['failures'] = dict(Counter(r[-1]['status'] for r in runs if r[-1]['status']!='ok'))
    return dict(summary=summary, seed=seed, count=count, joints=servo.joint_summary(stats),
                domains=domains, runs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--seed', type=int, default=360000)
    p.add_argument('--sessions', type=int, default=48)
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--strength', type=float, default=1.)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--ablate', action='store_true')
    mode.add_argument('--view', action='store_true')
    mode.add_argument('--video', type=Path)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--label')
    args = p.parse_args()
    if min(args.sessions, args.count, args.workers) < 1 or args.seed < 0 or not 0 <= args.strength <= 1.5:
        p.error('Positive counts, nonnegative seed and strength in [0,1.5] required')
    args.out.mkdir(exist_ok=True, parents=True)
    checkpoint = args.checkpoint or OUT/'long.npz'
    actor = direct.load(checkpoint)
    label = args.label or ('base' if checkpoint.resolve() == BASE.resolve() else checkpoint.stem)
    weights = ppo.load(fast.CHECKPOINT)
    if args.video or args.view:
        t = Randomized()
        t.actor, t.strength = actor, args.strength
        if args.video:
            ok = ppo.toss.video(weights, args.video, args.seed, args.count, table=t, rollout=fast.run)
            args.video.with_suffix('.domain.json').write_text(json.dumps(
                dict(t.profile, seed=args.seed, checkpoint=str(checkpoint), lag_counts=t.delays.tolist())))
        else:
            ok = ppo.toss.preview(weights, args.seed, False, table=t, rollout=fast.run)
        return 0 if ok else 1
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(weights,),
                             mp_context=mp.get_context('spawn')) as pool:
        for group in (('all', *GROUPS) if args.ablate else ('all',)):
            report = evaluate(pool, actor, args.seed, args.sessions, args.count, args.strength,
                              GROUPS if group=='all' else (group,))
            report['checkpoint'] = str(checkpoint)
            print(group, report['summary'], flush=True)
            path = args.out/f'{label}_{args.seed}_{args.strength:g}_{group}.json'
            path.write_text(json.dumps(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
