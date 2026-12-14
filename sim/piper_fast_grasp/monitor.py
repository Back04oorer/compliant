"""Read metrics and preview frames from NERO Pose training."""
from collections import deque
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
import re
from time import time
from statistics import median

from . import is_pose_config

RUN_GROUPS = ('nero_fast_grasp', 'lift20', 'tcp_tracking')
ACTIVE_PHASES = {'starting', 'initial_eval', 'warmup', 'training', 'final_eval'}
CHANGE_FIELDS = {
    'task': ('task', 'scene', 'layout_scale', 'lift_target_m', 'contact_region', 'start', 'arm_controller'),
    'reward': ('reward', 'liftoff_clearance_m', 'contact_bonus', 'liftoff_bonus',
               'time_cost_per_s', 'drift_deadband_m', 'drift_cost_per_m_s'),
}
CONFIG_DEFAULTS = {'scene': 'original', 'layout_scale': 1.0, 'contact_region': 'whole_finger', 'arm_controller': 'IK'}


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def read_run_json(run, name):
    path = run/name
    return read_json(path) if not path.is_symlink() else None


@dataclass
class Run:
    key: str
    path: Path
    config: dict
    record: dict
    state: dict
    started_at: float


def load_run(key, path):
    record = read_run_json(path, 'run.json') or {}
    config = read_run_json(path, 'config.json') or record.get('config')
    tracking = (isinstance(config, dict) and config.get('task') == 'tcp_tracking'
                and config.get('robot') == 'nero_agx_gripper' and config.get('observation') == 'joint_tcp_error')
    if not (is_pose_config(config) or tracking):
        return None
    started = record.get('started_at')
    if started is None:
        started = (path/'config.json').stat().st_mtime
    state = read_run_json(path, 'progress.json')
    if not state:
        timing = read_run_json(path, 'timing.json') or {}
        phase = 'complete' if timing else 'starting' if record else 'unknown'
        start = config.get('initial_timesteps', 0)
        state = dict(phase=phase, steps=timing.get('final_timesteps', start + timing.get('steps', 0)))
    if state.get('phase') in ACTIVE_PHASES and time()-state.get('updated', started) > 180:
        state['phase'] = 'stale'
    return Run(key, path, config, record, state, started)


def run_key(root, path):
    for group in RUN_GROUPS:
        if path.parent == (root/'outputs'/group).resolve():
            return f'{group}/{path.name}'
    return 'custom'


def list_runs(root, run_dir=None):
    runs = []
    for group in RUN_GROUPS:
        base = (root/'outputs'/group).resolve()
        if not base.is_dir():
            continue
        for path in base.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            run = load_run(f'{group}/{path.name}', path)
            if run:
                runs.append(run)
    if run_dir is not None and not any(run.path == run_dir.resolve() for run in runs):
        run = load_run('custom', run_dir.resolve())
        if run:
            runs.append(run)
    return sorted(runs, key=lambda run: (run.started_at, run.key), reverse=True)


def select_run(root, run_dir=None, key=None):
    if key is not None:
        if key == 'custom' and run_dir is not None:
            return load_run(key, run_dir.resolve())
        group, _, name = key.partition('/')
        if group not in RUN_GROUPS or name in ('', '.', '..') or '/' in name or '\0' in name:
            return None
        path = (root/'outputs'/group).resolve()/name
        return load_run(key, path) if path.is_dir() and not path.is_symlink() else None
    runs = list_runs(root, run_dir)
    if run_dir is not None:
        pinned = next((run for run in runs if run.path == run_dir.resolve()), None)
        if pinned:
            return pinned
    return next((run for run in runs if run.state.get('phase') in ACTIVE_PHASES), runs[0] if runs else None)


def checkpoint_source(root, run):
    source = run.record.get('source_checkpoint')
    if not run.record and run.config.get('resume'):
        source = dict(path=run.config['resume'])
    if not source:
        return None, None
    cwd = Path(run.record.get('cwd') or root)
    parent = (cwd/Path(source['path'])).parent.resolve()
    return source, parent


def source_changes(config, source_config):
    changes = {}
    for category, fields in CHANGE_FIELDS.items():
        differences = []
        for field in fields:
            default = CONFIG_DEFAULTS.get(field)
            before = source_config.get(field, default)
            after = config.get(field, default)
            if before is not None and after is not None and before != after:
                differences.append(dict(field=field, before=before, after=after))
        changes[category] = differences
    return changes


def catalog(root, run_dir=None):
    runs = list_runs(root, run_dir)
    by_path = {run.path: run for run in runs}
    entries = []
    for run in runs:
        source, source_dir = checkpoint_source(root, run)
        parent = by_path.get(source_dir) if source_dir != run.path else None
        entries.append(dict(id=run.key, name=run.path.name, group=run.key.partition('/')[0],
                            scene=run.config.get('scene'),
                            started_at=run.started_at, phase=run.state.get('phase', 'unknown'),
                            steps=run.state.get('steps'), task=run.config.get('task', 'grasp5'),
                            parent=parent.key if parent else None,
                            checkpoint=Path(source['path']).name if source else None,
                            source_name=source_dir.name if source_dir else None,
                            changes=source_changes(run.config, parent.config) if parent else None))
    return entries


def episodes(path):
    with path.open() as f:
        next(f, None)  # SB3 Monitor metadata
        for row in csv.DictReader(f):
            if row.get('best_alignment_m') is None or not row.get('best_lift_m'):
                continue
            yield (row['touched_both'] == 'True', row['success'] == 'True', float(row['best_lift_m'])*1000,
                   float(row['first_grasp_s']) if row.get('first_grasp_s') else None,
                   float(row['first_liftoff_s']) if row.get('first_liftoff_s') else None)


def metrics(rows):
    if not rows:
        return dict(n=0, contact=None, success=None, lift=None)
    return dict(n=len(rows), contact=100*sum(r[0] for r in rows)/len(rows),
                success=100*sum(r[1] for r in rows)/len(rows), lift=max(r[2] for r in rows))


def episode_summary(path):
    try:
        stat = path.stat()
        return summarize_episodes(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    except FileNotFoundError:
        # A retained baseline may have only the sampled chart and recent window.
        saved = read_run_json(path.parent, 'monitor_summary.json')
        if (isinstance(saved, dict) and isinstance(saved.get('count'), int)
                and isinstance(saved.get('recent'), list) and isinstance(saved.get('trend'), list)
                and isinstance(saved.get('sampled'), bool)):
            return saved['count'], saved['recent'], saved['trend'], saved['sampled']
        return 0, [], [], False


@lru_cache(maxsize=8)
def summarize_episodes(path, inode, size, modified_ns):
    recent = deque(maxlen=100)
    trend = []
    group = []
    count = 0
    for count, row in enumerate(episodes(path), 1):
        recent.append(row)
        group.append(row)
        if len(group) == 32:
            trend.append(dict(episode=count, **metrics(group)))
            group.clear()
    if group:
        trend.append(dict(episode=count, **metrics(group)))
    # Keep the chart and JSON response bounded while retaining the last group.
    stride = max(1, ceil(len(trend)/1000))
    if stride > 1:
        trend = trend[:-1:stride] + trend[-1:]
    return count, list(recent), trend, stride > 1


def clips_for(directory):
    batches = (directory/'best_rollouts').glob('steps_*_*/index.json')
    batches = [batch for batch in batches if re.fullmatch(r'steps_\d+_\d+', batch.parent.name)]
    for batch in sorted(batches, key=lambda item: int(item.parent.name.rsplit('_', 1)[1]), reverse=True):
        index = read_json(batch, {})
        clips = []
        for row in index.get('rollouts', []):
            rank = row['rank']
            name = f'rank_{rank:02d}.mp4'
            if (batch.parent/name).is_file():
                clips.append(dict(rank=rank, success=row['success'], lift=row['best_lift_m']*1000,
                                  end=index['end_step'], url=f'/media/fast-grasp/pose/{batch.parent.name}/{name}'))
        if clips:
            return clips
    return []


def snapshot(root, run_dir=None, key=None):
    selected = select_run(root, run_dir, key)
    if not selected:
        return dict(available=False)
    run, config, state = selected.path, selected.config, selected.state
    start = config.get('initial_timesteps', 0)
    target = start + config.get('steps', 0) + (config.get('rollout_size', 512) if config.get('benchmark') else 0)
    state['training_seconds'] = config.get('training_seconds')
    if config.get('task') == 'tcp_tracking':
        state.update(envs=config.get('n_envs'), seed=config.get('seed'), device=config.get('device'),
                     trend=read_run_json(run, 'tracking_curve.json') or [],
                     tracking_eval=read_run_json(run, 'tracking_eval.json'), clips=[],
                     replay=(run/'tracking.webm').is_file())
    else:
        add_grasp_metrics(run, config, state, start, target)
    record = selected.record
    source, parent = checkpoint_source(root, selected)
    changes = None
    if parent and parent != run:
        parent_key = run_key(root, parent)
        parent_run = select_run(root, run_dir, parent_key)
        if parent_run and parent_run.path == parent:
            source = dict(source, parent=parent_key, parent_name=parent.name)
            changes = source_changes(config, parent_run.config)
    details = dict(config=config, started_at=selected.started_at, command=record.get('command'),
                   cwd=record.get('cwd'), source_checkpoint=source, changes=changes,
                   source_known=bool(record) or 'resume' in config)
    return dict(available=True, id=selected.key, session=run.name, details=details,
                start=start, target=target, updated=time(), runs={'pose': state})


def add_grasp_metrics(run, config, state, start, target):
    count, recent, trend, sampled = episode_summary(run/'monitor.csv')
    evaluation = read_json(run/'after_deterministic.json')
    baseline = read_json(run/'baseline.json') or read_json(run/'baseline32.json')
    if baseline and evaluation and [(r['seed'], r.get('layout')) for r in baseline] == [
            (r['seed'], r.get('layout')) for r in evaluation]:
        paired = [(a['max_drift_m'], b['max_drift_m']) for a,b in zip(baseline,evaluation)
                  if a['max_drift_m'] is not None and b['max_drift_m'] is not None]
        state['paired_lifts'] = dict(count=len(baseline), old_held=sum(r['success'] for r in baseline),
                                    new_held=sum(r['success'] for r in evaluation), both=len(paired),
                                    old_cm=100*median(a for a,b in paired) if paired else None,
                                    new_cm=100*median(b for a,b in paired) if paired else None,
                                    old_exits=sum(r['held_xy_exit'] for r in baseline),
                                    new_exits=sum(r['held_xy_exit'] for r in evaluation))
    eval_step = target
    if not evaluation:
        checkpoint_eval = read_json(run/'checkpoint_eval.json')
        if checkpoint_eval:
            evaluation = checkpoint_eval['episodes']
            eval_step = checkpoint_eval['steps']
        else:
            initial_result = baseline if config.get('eval_layouts') and baseline else []
            evaluation = read_json(run/'before_deterministic.json', initial_result)
            eval_step = start
    frames = {}
    for field, name in (('frame', 'frame.jpg'), ('top_frame', 'top.jpg')):
        frame = run/name
        frames[field] = frame.stat().st_mtime_ns//1_000_000 if frame.is_file() else None
    grasp_times = [row[3] for row in recent if row[3] is not None]
    if config.get('liftoff_clearance_m') == .01:
        state['liftoff_episodes'] = sum(row[4] is not None for row in recent)
    preview = read_json(run/'preview.json')
    policy_frame = run/'policy_side.jpg'
    state['preview_steps'] = (preview['steps'] if preview and policy_frame.is_file()
                              and time()-policy_frame.stat().st_mtime < 5 else None)
    state['contact_region'] = config.get('contact_region', 'whole_finger')
    state['inner_contact_eval'] = read_json(run/'inner_contact_eval.json')
    state.update(lift_target_m=config.get('lift_target_m', .05),
                 first_grasp_s=median(grasp_times) if grasp_times else None, **frames,
                 envs=config.get('n_envs'), seed=config.get('seed'), device=config.get('device'),
                 recent=metrics(recent), episodes=count, trend=trend, trend_sampled=sampled, clips=clips_for(run),
                 evaluation=dict(n=len(evaluation), held=sum(r['success'] for r in evaluation), steps=eval_step))


def media(root, route, run_dir=None, key=None):
    if route == '/media/fast-grasp/tracking.webm':
        selected = select_run(root, run_dir, key)
        if selected and selected.config.get('task') == 'tcp_tracking':
            path = selected.path/'tracking.webm'
            return path if not path.is_symlink() else None
        return None
    match = re.fullmatch(r'/media/fast-grasp/pose/(?:(frame\.jpg|top\.jpg)|(steps_\d+_\d+)/(rank_0[1-4]\.mp4))', route)
    selected = select_run(root, run_dir, key) if match else None
    if not selected:
        return None
    run = selected.path
    frame, batch, clip = match.groups()
    path = run/frame if frame else run/'best_rollouts'/batch/clip
    return path if path.resolve().is_relative_to(run.resolve()) else None
