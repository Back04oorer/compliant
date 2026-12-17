"""Independent CPU audits with a common moving spring probe and post-release checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from .compliant_eval import (AXIS_PAIRS, BASE, CASES, LOW_CASES, SINE_CASES, SINE_PAIRS, SWEEP,
                             TRAVEL_CASES, XYZ_CASES, Pulse, command, controller, summary)
from .compliant_vision import SurfaceTracker, camera_source
from .mit_fp_vision import TopCamTracker, plant
from .mit_student import digest
from .mit_trial_eval import trial_episode
from .residual_policy import MAX_PUSH_TICKS
from .residual_student import ResidualStudent, default_stiffness, wide_model
from .run_record import write_json


def return_time(tips, target, end):
    """Seconds to the first full 50 ms inside 8 mm of the original XY, within 0.5 s."""
    run = 0
    for i, tip in enumerate(tips[end:end+50], 1):
        run = run+1 if np.linalg.norm(tip[:2]-target) <= .008 else 0
        if run == 5:
            return i/100.
    return None


def probe_load(tick, retreat):
    """800 N/m unilateral probe moves 20 mm, holds, then withdraws."""
    excursion = .020*max(0., min(1., (tick+1)/12., (40-tick)/10.))
    return min(25., max(0., 800.*(excursion-retreat)))


def travel_time(case, seed, clean, surface):
    """Choose when the experimenter pushes. The controller never sees this schedule."""
    if case not in TRAVEL_CASES or case in ('descent', 'carry3d', *LOW_CASES):
        return None
    rng = np.random.default_rng([seed, 534])
    if case == 'depart':
        return int(rng.integers(2, 9))
    height = .055 if case in ('anytime', 'sweep') else .085
    end = next((i+1 for i, p in enumerate(clean) if p[2]-surface < height), len(clean))
    if case in ('anytime', 'sweep'):
        return int(rng.integers(2, max(3, end+1)))
    return max(2, int(end*rng.uniform(.30, .82)))


def seconds(value):
    """Convert a CLI time in seconds to 100 Hz ticks, including exact zero."""
    if value == 'random':
        return value
    ticks = float(value)*100
    if not 0 <= ticks <= MAX_PUSH_TICKS or abs(ticks-round(ticks)) > 1e-8:
        raise argparse.ArgumentTypeError('Expected random or 0–2 s in 0.01 s steps')
    return round(ticks)


def timing_ticks(value, seed, stream):
    # Share timing across forces and signs for a given layout, independently of direction.
    if value == 'random':
        return int(np.random.default_rng([seed, stream]).integers(MAX_PUSH_TICKS+1))
    return value


def local_recovery(tips, origin, end):
    """Time to three successive samples within 12 mm in 3D after release."""
    run = 0
    for i, tip in enumerate(tips[end:end+45], 1):
        run = run+1 if np.linalg.norm(tip-origin) <= .012 else 0
        if run == 3:
            return i*.01
    return None


class AuditPulse(Pulse):
    def __init__(self, env, case, seed, unloaded):
        super().__init__(env, 'long' if case == 'probe' else case, seed)
        self.case = case
        self.centers, self.loads, self.unloaded = [], [], unloaded
        self.direction = command('low10', seed)[0]/10.
        if case == 'probe':
            self.duration = 40

    def schedule(self, seed, clean, duration=None, onset=None):
        self.scheduled = travel_time(self.case, seed, clean, self.env.surface)
        if self.case == 'clean':
            return
        if self.case == 'probe' and (duration is not None or onset is not None):
            raise ValueError('The moving probe needs its original timing')
        if duration is not None:
            self.duration = timing_ticks(duration, seed, 782)
            if self.duration == 0:
                self.force = np.zeros_like(self.force)
                self.scheduled = None
                return
        if onset is not None:
            self.scheduled = timing_ticks(onset, seed, 783)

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
            if self.case in (*XYZ_CASES, *TRAVEL_CASES):
                unit = self.force/np.linalg.norm(self.force)
                travel = 1000*(np.array(self.tips[self.start:end])-self.origin)
                if self.case in SINE_CASES:
                    info['along_force_mm'] = (travel @ unit).tolist()
                info.update(onset_xyz=self.origin.tolist(), onset_z_mm=1000*float(self.origin[2]-self.env.surface),
                            local_yield_mm=float(travel[-1] @ unit), local_delta_mm=travel[-1].tolist(),
                            local_100ms_mm=float(travel[9] @ unit) if self.duration >= 10 else None,
                            local_return_s=local_recovery(self.tips, self.origin, end))
                if self.duration >= 50:
                    # The initial 250 ms are transient. Compare the first settled
                    # interval with the last 100 ms, including transverse drift.
                    info['hold_drift_mm'] = float(np.linalg.norm(travel[-10:].mean(0)-travel[25:35].mean(0)))
            if self.case in ('low6', 'low10', 'low14', 'long', 'probe', *XYZ_CASES, *TRAVEL_CASES):
                info['release_xy_mm'] = float(1000*np.linalg.norm(self.tips[end-1][:2]-target))
                info['release_z_mm'] = float(1000*(self.tips[end-1][2]-self.env.surface))
                grasp = getattr(self.env, 'first_grasp_s', None)
                if grasp is not None and grasp >= end*.01:
                    info['release_to_grasp_s'] = float(grasp-end*.01)
        return info


def initialize():
    global env
    torch.set_num_threads(1)
    env = plant()
    env.delayed_gripper()


def make_controller(policy, stiffness, old, responsive=False, fine=False, wrist_check=False, wrist_reserve=False):
    if policy is None or old:
        if responsive or fine or wrist_check or wrist_reserve:
            raise ValueError('Admittance profiles require a residual checkpoint')
        return controller(BASE, policy, env)
    return ResidualStudent(BASE, policy, env, stiffness, responsive=responsive, fine=fine, wrist_check=wrist_check,
                           wrist_reserve=wrist_reserve)


def episodes(ctrl, seed, cases, tracker=None, *, duration=None, onset=None):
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
        pulse.schedule(seed, clean, duration, onset)
        frames = []
        camera = camera_source(env, tracker, frames) if tracker else None
        active = []

        def record_step(action):
            # Align decisions to actual 100 Hz steps, including missed camera frames.
            response = getattr(ctrl, 'response', None)
            active.append(response is not None and getattr(ctrl, 'in_window', True) and bool(response.mix[0] > 0))
            return pulse.step(action)

        with patch.object(env, 'step', record_step):
            row = trial_episode(env, ctrl, job, camera=camera)
        if case == 'clean':
            clean = pulse.tips
        row.update(pulse.metrics(clean, np.asarray(layout[:2])))
        row['scheduled_onset'] = pulse.scheduled
        if pulse.start is not None:
            start = pulse.start
            row['prior_active'] = any(active[:start+1])
            if not row['prior_active']:
                row['trigger_ms'] = next((10*i for i, on in enumerate(active[start:start+pulse.applied]) if on), None)
                if row['trigger_ms'] is not None and pulse.applied == pulse.duration:
                    row['active_to_release'] = all(active[start+row['trigger_ms']//10:start+pulse.applied])
        row.update(layout=layout, grasp=env.first_grasp_s, lift=env.first_height_s,
                   table=env.table_touch, top=env.top_touch,
                   options=getattr(ctrl, 'options', []) if row['started'] else [])
        if tracker:
            row['frames'] = frames
        rows.append(row)
    return rows


def job_rows(job):
    policy, stiffness, old, responsive, fine, wrist_check, wrist_reserve, seed, cases, duration, onset = job
    return episodes(make_controller(policy, stiffness, old, responsive, fine, wrist_check, wrist_reserve), seed, cases,
                    duration=duration, onset=onset)


def paired_response(rows):
    """Half the signed difference cancels motion shared by opposite pushes."""
    by_case = {(r['seed'], r['case']): r for r in rows}
    pairs = [(f'touch{n}', f'back{n}') for n in SWEEP]
    pairs.extend([*AXIS_PAIRS, ('feather', 'feather_back'), *SINE_PAIRS])
    result = {}
    for pos, neg in pairs:
        valid = []
        for (seed, case), a in by_case.items():
            if case != pos:
                continue
            b = by_case.get((seed, neg))
            if (b is not None and 'local_yield_mm' in a and 'local_yield_mm' in b
                    and a['onset'] == b['onset'] and a['applied_ticks'] == b['applied_ticks']
                    and np.allclose(a['force_xyz'], -np.asarray(b['force_xyz']))):
                valid.append((a, b))
        if valid:
            metrics = dict(pairs=len(valid))
            if pos in SINE_CASES:
                traces = [.5*(np.array(a['along_force_mm'])+np.array(b['along_force_mm'])) for a, b in valid]
                metrics['peak_mm'] = float(np.median(np.max(traces, axis=1)))
            for metric in ('local_100ms_mm', 'local_yield_mm'):
                values = [.5*(a[metric]+b[metric]) for a, b in valid
                          if a.get(metric) is not None and b.get(metric) is not None]
                if values:
                    metrics[metric] = float(np.median(values))
            result[pos] = metrics
    return result


def report(rows):
    stats = summary(rows)
    for key, group in stats.items():
        subset = [r for r in rows if r['case'] == key]
        group.update(interventions=sum(any(r['options']) for r in subset),
                     returns=sum(r.get('return_s') is not None for r in subset),
                     returned_success=sum(r.get('return_s') is not None and r['success'] for r in subset))
        group['grasped_after_release'] = sum('release_to_grasp_s' in r and r['success'] for r in subset)
        if key in (*XYZ_CASES, *TRAVEL_CASES):
            group['triggered'] = sum(r.get('trigger_ms') is not None for r in subset)
            group['active_to_release'] = sum(r.get('active_to_release', False) for r in subset)
            group['prior_active'] = sum(r.get('prior_active', False) for r in subset)
            group['yield_return_grasp'] = sum(
                r.get('trigger_ms') is not None and r.get('local_yield_mm', 0.) > 12.
                and r.get('local_return_s') is not None and 'release_to_grasp_s' in r and r['success']
                for r in subset)
            group['local_returned_success'] = sum(r.get('local_return_s') is not None and r['success'] for r in subset)
            group['above_85mm'] = sum(r.get('onset_z_mm', 0) >= 85 for r in subset)
            group['along_force'] = sum(r.get('local_yield_mm', 0) > 0 for r in subset)
        for metric in ('peak_n', 'impulse_ns', 'return_s', 'release_xy_mm', 'release_z_mm', 'trigger_ms',
                       'yield_50ms_mm', 'release_to_grasp_s', 'onset_z_mm', 'local_yield_mm', 'local_return_s',
                       'hold_drift_mm'):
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
    if 'probe' in args.cases and (args.duration_s is not None or args.onset_s is not None):
        raise ValueError('Use --cases clean sweep or other non-probe cases for variable timing')
    if args.surface and not args.vision:
        raise ValueError('--surface requires RGB-D evaluation with --vision')
    if args.policy and not args.old:
        payload = torch.load(args.policy, map_location='cpu', weights_only=True)
        args.responsive |= wide_model(payload)
        if args.stiffness is None:
            args.stiffness = default_stiffness(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first, args.first+args.count)
    rows = []
    info = dict(policy=digest(args.policy) if args.policy else None, base=digest(BASE), mujoco=mujoco.__version__,
                vision=args.vision, surface=args.surface, stiffness=args.stiffness, responsive=args.responsive,
                fine=args.fine, wrist_check=args.wrist_check, cases=args.cases, first=args.first, count=args.count,
                duration_ticks=args.duration_s, onset_ticks=args.onset_s, wrist_reserve=args.wrist_reserve)
    if args.vision:
        initialize()
        ctrl = make_controller(args.policy, args.stiffness, args.old, args.responsive, args.fine, args.wrist_check,
                               args.wrist_reserve)
        folder = args.output.with_suffix('.frames')
        folder.mkdir()
        env.reset(seed=0)
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            tracker = (SurfaceTracker if args.surface else TopCamTracker)(env, renderer, folder)
            for seed in seeds:
                group = episodes(ctrl, seed, args.cases, tracker, duration=args.duration_s, onset=args.onset_s)
                rows.extend(group)
                print(seed, [r['success'] for r in group], flush=True)
                write_json(folder/'partial.json', dict(**info, rows=rows))
    else:
        jobs = [(args.policy, args.stiffness, args.old, args.responsive, args.fine, args.wrist_check,
                 args.wrist_reserve, seed, args.cases, args.duration_s, args.onset_s)
                for seed in seeds]
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
            rows = [r for group in pool.map(job_rows, jobs) for r in group]
    stats = report(rows)
    write_json(args.output, dict(**info, summary=stats, paired_response=paired_response(rows), rows=rows))
    print({k:v['success'] for k,v in stats.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--old', action='store_true', help='Use the previous categorical PPO')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stiffness', type=float, help='N/m, defaults to 40 for range, 60 for touch, 400 otherwise')
    parser.add_argument('--fine', action='store_true', help='Compensate sub-newton under-response in range models')
    parser.add_argument('--wrist-check', action='store_true', help='Test the estimated load before low-height onset')
    parser.add_argument('--wrist-reserve', action='store_true', help='Reserve 0.18 rad at joint 6 during yielding')
    parser.add_argument('--responsive', action='store_true', help='Use bounded velocity lead for the touch controller')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--first', type=int, default=319000)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--vision', action='store_true')
    parser.add_argument('--surface', action='store_true', help='Check visible cube surfaces during occlusion')
    parser.add_argument('--duration-s', type=seconds, help='Push duration in seconds, 0–2 or random. 0 gives no push')
    parser.add_argument('--onset-s', type=seconds, help='Override push start time in seconds, 0–2 or random')
    parser.add_argument('--cases', nargs='+', choices=[*CASES, *XYZ_CASES, *TRAVEL_CASES, 'probe'])
    args = parser.parse_args()
    if args.cases is None and (args.duration_s is not None or args.onset_s is not None):
        args.cases = ['clean', 'sweep']
    if args.cases is None:
        args.cases = ['clean', 'low10', 'long'] if args.vision else ['clean', 'low10', 'long', 'probe']
    run(args)
