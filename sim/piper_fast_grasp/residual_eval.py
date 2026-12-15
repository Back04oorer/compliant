"""Independent CPU audits with a common moving spring probe and post-release checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from .compliant_eval import BASE, CASES, Pulse, command, controller, summary
from .compliant_vision import camera_source
from .mit_fp_vision import TopCamTracker, plant
from .mit_student import digest
from .mit_trial_eval import trial_episode
from .residual_student import ResidualStudent
from .run_record import write_json


def return_time(tips, target, end):
    """Seconds to the first full 50 ms inside 8 mm of the original XY, within 0.5 s."""
    run = 0
    for i, tip in enumerate(tips[end:end+50], 1):
        run = run+1 if np.linalg.norm(tip-target) <= .008 else 0
        if run == 5:
            return i/100.
    return None


def probe_load(tick, retreat):
    """800 N/m unilateral probe moves 20 mm, holds, then withdraws."""
    excursion = .020*max(0., min(1., (tick+1)/12., (40-tick)/10.))
    return min(25., max(0., 800.*(excursion-retreat)))


class AuditPulse(Pulse):
    def __init__(self, env, case, seed, unloaded):
        super().__init__(env, 'long' if case == 'probe' else case, seed)
        self.case = case
        self.centers, self.loads, self.unloaded = [], [], unloaded
        self.direction = command('low10', seed)[0]/10.
        if case == 'probe':
            self.duration = 40

    def step(self, action):
        e = self.env
        center = e.data.xipos[self.body, :2].copy()
        self.centers.append(center)
        if self.case == 'probe':
            if self.start is None and e.data.site_xpos[e.tip, 2]-e.surface < .055:
                self.start = e.steps
            if self.start is not None and e.steps-self.start < self.duration:
                ref = self.unloaded[min(e.steps, len(self.unloaded)-1)]
                load = probe_load(e.steps-self.start, (center-ref) @ self.direction)
                self.force = self.direction*load
                self.loads.append(load)
        return super().step(action)

    def metrics(self, clean, target):
        if self.case == 'probe':
            info = self.report([])
            info.update(force_xy=None, peak_n=max(self.loads, default=0.), impulse_ns=sum(self.loads)*.01,
                        probe_dir=self.direction.tolist(), probe_loads=self.loads)
        else:
            info = self.report(clean)
        if self.start is not None and self.applied == self.duration:
            end = self.start+self.duration
            info['return_s'] = return_time(self.tips, target, end)
            if self.case in ('low6', 'low10', 'low14', 'long', 'probe'):
                info['release_xy_mm'] = float(1000*np.linalg.norm(self.tips[end-1]-target))
        return info


def initialize():
    global env
    torch.set_num_threads(1)
    env = plant()
    env.delayed_gripper()


def make_controller(policy, stiffness, old):
    if policy is None or old:
        return controller(BASE, policy, env)
    return ResidualStudent(BASE, policy, env, stiffness)


def episodes(ctrl, seed, cases, tracker=None):
    env.reset(seed=seed)
    layout = env.initial_box_xy_yaw
    job = dict(seed=seed, layout=layout, bias_xy=[0., 0.])
    rows, clean, unloaded = [], [], []
    if 'probe' in cases:
        # All policies see the same prescribed path, including on layouts where
        # they would have intervened even without a push.
        shadow = AuditPulse(env, 'clean', seed, [])
        with patch.object(env, 'step', shadow.step):
            trial_episode(env, controller(BASE, None, env), job)
        unloaded = shadow.centers
    for case in cases:
        pulse = AuditPulse(env, case, seed, unloaded)
        frames = []
        camera = camera_source(env, tracker, frames) if tracker else None
        with patch.object(env, 'step', pulse.step):
            row = trial_episode(env, ctrl, job, camera=camera)
        if case == 'clean':
            clean = pulse.tips
        row.update(pulse.metrics(clean, np.asarray(layout[:2])))
        row.update(layout=layout, grasp=env.first_grasp_s, lift=env.first_height_s,
                   table=env.table_touch, top=env.top_touch,
                   options=getattr(ctrl, 'options', []) if row['started'] else [])
        if tracker:
            row['frames'] = frames
        rows.append(row)
    return rows


def job_rows(job):
    policy, stiffness, old, seed, cases = job
    return episodes(make_controller(policy, stiffness, old), seed, cases)


def report(rows):
    stats = summary(rows)
    for key, group in stats.items():
        subset = [r for r in rows if r['case'] == key]
        group.update(interventions=sum(any(r['options']) for r in subset),
                     returns=sum(r.get('return_s') is not None for r in subset),
                     returned_success=sum(r.get('return_s') is not None and r['success'] for r in subset))
        for metric in ('peak_n', 'impulse_ns', 'return_s', 'release_xy_mm'):
            values = [r[metric] for r in subset if r.get(metric) is not None]
            if values:
                group['median_'+metric] = round(float(np.median(values)), 4)
    return stats


def run(args):
    if args.output.exists() or min(args.count, args.workers) < 1:
        raise ValueError('Use a fresh output and positive count and workers')
    if args.cases[0] != 'clean' or len(args.cases) != len(set(args.cases)):
        raise ValueError('Use distinct cases with clean first')
    if args.old and args.policy is None:
        raise ValueError('--old needs a categorical --policy checkpoint')
    if args.vision and 'probe' in args.cases:
        raise ValueError('The matched probe requires a CPU true-pose reference')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first, args.first+args.count)
    rows = []
    info = dict(policy=digest(args.policy) if args.policy else None, base=digest(BASE), mujoco=mujoco.__version__,
                vision=args.vision, stiffness=args.stiffness, cases=args.cases, first=args.first, count=args.count)
    if args.vision:
        initialize()
        ctrl = make_controller(args.policy, args.stiffness, args.old)
        folder = args.output.with_suffix('.frames')
        folder.mkdir()
        env.reset(seed=0)
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            tracker = TopCamTracker(env, renderer, folder)
            for seed in seeds:
                group = episodes(ctrl, seed, args.cases, tracker)
                rows.extend(group)
                print(seed, [r['success'] for r in group], flush=True)
                write_json(folder/'partial.json', dict(**info, rows=rows))
    else:
        jobs = [(args.policy, args.stiffness, args.old, seed, args.cases) for seed in seeds]
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
            rows = [r for group in pool.map(job_rows, jobs) for r in group]
    stats = report(rows)
    write_json(args.output, dict(**info, summary=stats, rows=rows))
    print({k:v['success'] for k,v in stats.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--old', action='store_true', help='Use the previous categorical PPO')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stiffness', type=float, default=400.)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--first', type=int, default=319000)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--vision', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=[*CASES, 'probe'])
    args = parser.parse_args()
    if args.cases is None:
        args.cases = ['clean', 'low10', 'long'] if args.vision else ['clean', 'low10', 'long', 'probe']
    run(args)
