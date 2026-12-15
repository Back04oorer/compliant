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


def command(case, seed):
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

    def step(self, action):
        e = self.env
        z = e.data.site_xpos[e.tip, 2]-e.surface
        if self.start is None and self.duration:
            if self.case == 'early':
                trigger = e.steps == 25
            elif self.case == 'lift':
                trigger = e.first_grasp_s is not None and z > .15
            else:
                trigger = z < .055
            if trigger:
                self.start = e.steps
        active = self.start is not None and e.steps < self.start+self.duration
        wrench = e.data.xfrc_applied[self.body]
        if active:
            wrench[:2] = self.force
            self.applied += 1
        try:
            result = self.advance(action)
        finally:
            wrench[:] = 0.
        self.tips.append(e.data.site_xpos[e.tip, :2].copy())
        self.peak_speed = max(self.peak_speed, float(np.max(abs(e.data.qvel[e.dofs]))))
        return result

    def report(self, clean):
        info = dict(case=self.case, force_xy=self.force.tolist(), requested_ticks=self.duration,
                    onset=self.start, applied_ticks=self.applied, peak_rad_s=self.peak_speed)
        if self.start is None:
            return info
        end = self.start+self.duration
        if self.applied == self.duration and len(clean) >= end:
            offset = np.array(self.tips[self.start:end])-np.array(clean[self.start:end])
            filtered = 1.-np.exp(-np.arange(1, self.duration+1)/7.)
            error = offset - filtered[:, None]*self.force/500.
            info['yield_mm'] = float(1000*offset[-1] @ self.force/np.linalg.norm(self.force))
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
