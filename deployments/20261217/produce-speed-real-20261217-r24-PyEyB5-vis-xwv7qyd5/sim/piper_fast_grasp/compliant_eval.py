"""Paired force-pulse audits using the original CPU MuJoCo StudentTrial and contact checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .mit_fp_vision import plant
from .mit_student import MitStudent, digest, ik, load, tip_kinematics
from .mit_trial_eval import trial_episode
from .run_record import write_json

BASE = Path('outputs/pose_student/topcam_center_20x30_02/fit/student.pt')
RULE = '9mm'
# Magnitude in N, duration in 100 Hz periods. 0.055 m is measured from the table.
CASES = {'clean': (0, 0), 'early': (10, 15), 'low6': (6, 15), 'low10': (10, 15),
         'low14': (14, 15), 'long': (10, 25), 'lift': (10, 15), 'prior': (10, 15)}
XYZ_CASES = ('up', 'down', 'oblique_up', 'oblique_down', 'random3d')
SWEEP = (.05, .1, .15, .2, .25, .5, .75, *range(1, 21))
FORCE_PAIRS = {f'{name}{n}': n*sign for n in SWEEP
               for name, sign in (('touch', 1), ('back', -1))}
SINE_PEAKS = (2, 10, 20)
SINE_PAIRS = [(f'sine{n}', f'sine_back{n}') for n in SINE_PEAKS]
SINE_CASES = tuple(case for pair in SINE_PAIRS for case in pair)
FORCE_PAIRS.update({case: sign*n for n, pair in zip(SINE_PEAKS, SINE_PAIRS)
                    for case, sign in zip(pair, (1, -1))})
FORCE_PAIRS.update(feather=.5, feather_back=-.5, quick2=2., quick20=20.)
LOW_CASES = {f'late{n}': n for n in (.5, 1, 2, 5, 10, 15, 20)}
AXIS_FORCES = {'light_up': (0., 0., 2.), 'light_down': (0., 0., -2.),
               'light_x': (2., 0., 0.), 'light_nx': (-2., 0., 0.),
               'light_y': (0., 2., 0.), 'light_ny': (0., -2., 0.)}
AXIS_PAIRS = [('light_x', 'light_nx'), ('light_y', 'light_ny'), ('light_up', 'light_down')]
for axis in 'xyz':
    names = (f'high_{axis}', f'high_n{axis}')
    AXIS_PAIRS.append(names)
    for name, sign in zip(names, (1, -1)):
        AXIS_FORCES[name] = tuple(20.*sign if axis == d else 0. for d in 'xyz')
TRAVEL_CASES = ('depart', 'travel', 'travel_up', 'travel_down', 'anytime', 'descent', 'carry3d',
                *FORCE_PAIRS, *AXIS_FORCES, *LOW_CASES, 'sweep')


def command(case, seed):
    if case == 'sweep':
        rng = np.random.default_rng([seed, 925])
        vector = rng.standard_normal(3)
        return vector/np.linalg.norm(vector)*rng.uniform(0., 20.), int(rng.integers(8, 36))
    if case in AXIS_FORCES:
        return np.array(AXIS_FORCES[case]), 25
    if case in FORCE_PAIRS or case in LOW_CASES:
        vector = command('random3d', seed)[0]
        magnitude = LOW_CASES[case] if case in LOW_CASES else FORCE_PAIRS[case]
        return vector/np.linalg.norm(vector)*magnitude, 10 if case.startswith('quick') else 25
    if case in TRAVEL_CASES:
        case = case.removeprefix('travel_') if case.startswith('travel_') else 'random3d'
    if case == 'random3d':
        rng = np.random.default_rng([seed, 12345])
        vector = rng.standard_normal(3)
        return vector/np.linalg.norm(vector)*rng.uniform(5., 16.), int(rng.integers(8, 26))
    if case in XYZ_CASES:
        xy = command('long', seed)[0] if case.startswith('oblique') else np.zeros(2)
        vector = np.r_[xy, 10. if case.endswith('up') else -10.]
        return 10.*vector/np.linalg.norm(vector), 25
    force, periods = CASES[case]
    if case == 'prior':
        sign = (-1 if seed % 2 else 1) * (-1 if seed >= 315000 else 1)
        return np.array([0, sign*force]), periods
    angle = seed % 8 * (np.pi/4)
    return force*np.array([np.cos(angle), np.sin(angle)]), periods


class Pulse:
    def __init__(self, env, case, seed):
        self.env, self.advance, self.case = env, env.step, case
        self.body = env.model.body('gripper_base').id
        self.force, self.duration = command(case, seed)
        self.start = None
        self.applied = 0
        self.tips = []
        self.peak_speed = 0.
        self.scheduled = None
        self.origin = None
        self.scales = []

    def step(self, action):
        e = self.env
        z = e.data.site_xpos[e.tip, 2]-e.surface
        if self.start is None and self.duration:
            if self.scheduled is not None:
                trigger = e.steps == self.scheduled
            elif self.case == 'early':
                trigger = e.steps == 25
            elif self.case in ('lift', 'carry3d'):
                trigger = e.first_grasp_s is not None and z > .15
            elif self.case == 'descent':
                trigger = z < .090
            elif self.case in LOW_CASES:
                trigger = z < .055
            elif self.case in TRAVEL_CASES:
                raise ValueError('Travel push needs a reference time')
            else:
                trigger = z < .055
            if trigger:
                self.start = e.steps
        active = self.start is not None and e.steps < self.start+self.duration
        if active and self.origin is None:
            self.origin = e.data.site_xpos[e.tip].copy()
        wrench = e.data.xfrc_applied[self.body]
        wrench[:] = 0.
        if active:
            wrench[:len(self.force)] = self.force
            if self.case in SINE_CASES:
                scale = np.sin(np.pi*(self.applied+.5)/self.duration)
                wrench[:3] *= scale
                self.scales.append(float(scale))
            self.applied += 1
        try:
            result = self.advance(action)
        finally:
            wrench[:] = 0.
        self.tips.append(e.data.site_xpos[e.tip].copy())
        self.peak_speed = max(self.peak_speed, float(np.max(abs(e.data.qvel[e.dofs]))))
        return result

    def report(self, clean):
        axes = len(self.force)
        info = dict(case=self.case, force_xy=self.force[:2].tolist(), requested_ticks=self.duration,
                    onset=self.start, applied_ticks=self.applied, peak_rad_s=self.peak_speed)
        if axes == 3:
            info['force_xyz'] = self.force.tolist()
        if self.case in SINE_CASES:
            # force_xyz holds the peak vector. Samples are centered in 10 ms intervals.
            info.update(force_scales=self.scales, impulse_ns=float(.01*sum(self.scales)*np.linalg.norm(self.force)))
        if self.start is None:
            return info
        end = self.start+self.duration
        if self.applied == self.duration and len(clean) >= end:
            offset = np.array(self.tips[self.start:end])[:, :axes]-np.array(clean[self.start:end])[:, :axes]
            projection = 1000*offset @ (self.force/np.linalg.norm(self.force))
            info['yield_mm'] = float(projection[-1])
            if axes == 3:
                if self.duration >= 5:
                    info['yield_50ms_mm'] = float(projection[4])
                info['release_offset_mm'] = (1000*offset[-1]).tolist()
            else:
                filtered = 1.-np.exp(-np.arange(1, self.duration+1)/7.)
                error = offset - filtered[:, None]*self.force/500.
                info['spring_rmse_mm'] = float(1000*np.sqrt(np.mean(np.sum(error**2, axis=1))))
        return info


class RetryStudent(MitStudent):
    """Fixed 9 mm retry from the feasibility experiment, without any learned recovery."""
    def predict(self, state, pose, *, previous_opening=None):
        if self.progress is None:
            self.options = []
            self.left = 0
        self.observe(state, pose)
        e = self.env
        tip = self.pending.previous
        z = tip[2]-e.surface
        error = self.pending.xy-tip[:2]
        if (not self.left and len(self.options) < 2 and .029 < z < .042
                and state.width > .054 and np.linalg.norm(error) > .009):
            self.left = 20
            self.options.append(2)
        if not self.left:
            return super().predict(state, pose, previous_opening=previous_opening)
        self.left -= 1
        action = np.r_[np.clip(.65*error, -.016, .016), np.clip(.7*(.065-z), -.015, .025), 0., .6]
        goal = np.r_[ik(e, np.asarray(state.q), state.width, action), .080]
        e.reference.qpos[e.qa] = goal[:7]
        tip_kinematics(e)
        return action, goal, np.stack((tip, e.reference.site_xpos[e.tip]))


def policy_id(policy):
    return policy if policy in (None, RULE) else digest(policy)


def controller(base, policy, env):
    if policy is None:
        return MitStudent(load(base), env)
    if policy == RULE:
        return RetryStudent(load(base), env)
    from .compliant_policy import RecoveryStudent
    return RecoveryStudent(base, policy, env)


def initialize(base, policy):
    global env, ctrl
    env = plant()
    env.delayed_gripper()
    ctrl = controller(base, policy, env)


def run(seed, cases):
    env.reset(seed=seed)
    job = dict(seed=seed, layout=env.initial_box_xy_yaw, bias_xy=[0., 0.])
    rows, clean = [], []
    for case in cases:
        pulse = Pulse(env, case, seed)
        with patch.object(env, 'step', pulse.step):
            row = trial_episode(env, ctrl, job)
        if case == 'clean':
            clean = pulse.tips
        row.update(**pulse.report(clean), layout=job['layout'], grasp=env.first_grasp_s,
                   lift=env.first_height_s, table=env.table_touch, top=env.top_touch,
                   options=getattr(ctrl, 'options', []))
        rows.append(row)
    return rows


def summary(rows):
    result = {}
    for case in dict.fromkeys(r['case'] for r in rows):
        group = [r for r in rows if r['case'] == case]
        good = [r for r in group if r['success']]
        metrics = dict(n=len(group), success=len(good), pushed=sum(r['applied_ticks'] > 0 for r in group),
                       pushed_success=sum(r['applied_ticks'] > 0 for r in good),
                       full_push=sum(0 < r['applied_ticks'] == r['requested_ticks'] for r in group),
                       table=sum(r['table'] for r in group), top=sum(r['top'] for r in group),
                       empty=sum('空夹' in r.get('error', '') for r in group),
                       under2=sum(r['measured_s'] <= 2. for r in good),
                       paired=len([r for r in group if 'yield_mm' in r]))
        for key in ('measured_s', 'yield_mm', 'spring_rmse_mm', 'peak_rad_s'):
            values = [r[key] for r in (good if key == 'measured_s' else group) if key in r]
            if values:
                metrics['median_'+key] = round(float(np.median(values)), 3)
        result[case] = metrics
    return result


def policy_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--policy', type=Path)
    group.add_argument('--rule', dest='policy', action='store_const', const=RULE,
                       help='Run the fixed 9 mm recovery rule instead of a PPO checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    policy_arguments(parser)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--first', type=int, default=316000)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES)[:-1])
    args = parser.parse_args()
    if min(args.workers, args.count) < 1 or args.output.exists():
        parser.error('Use positive counts and a fresh output path')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize,
                             initargs=(args.base, args.policy)) as pool:
        groups = pool.map(partial(run, cases=args.cases), range(args.first, args.first+args.count))
        rows = [row for group in groups for row in group]
    report = summary(rows)
    print(report, flush=True)
    write_json(args.output, dict(base=digest(args.base), policy=policy_id(args.policy),
                                 summary=report, rows=rows))


if __name__ == '__main__':
    main()
