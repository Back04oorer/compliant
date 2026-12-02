"""Read the active B training comparison on the training machine."""
import csv
import json
import re
from time import time


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def session_paths(root):
    base = (root/'outputs/fast_grasp').resolve()
    meta = read_json(base/'live_session.json')
    if not meta:
        return None
    dirs = []
    for key in ('session', 'source'):
        name = meta[key]
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Invalid training directory')
        directory = (base/name).resolve()
        if directory.parent != base:
            raise ValueError('Invalid training directory')
        dirs.append(directory)
    return meta, *dirs


def episodes(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        next(f, None)  # SB3 Monitor metadata
        for row in csv.DictReader(f):
            if row.get('best_alignment_m') is None:
                continue
            rows.append((row['touched_both'] == 'True', row['success'] == 'True',
                         float(row['best_lift_m'])*1000))
    return rows


def metrics(rows):
    if not rows:
        return dict(n=0, contact=None, success=None, lift=None)
    return dict(n=len(rows), contact=100*sum(r[0] for r in rows)/len(rows),
                success=100*sum(r[1] for r in rows)/len(rows), lift=max(r[2] for r in rows))


def clips_for(directory, variant, origin):
    for batch in sorted((directory/'best_rollouts').glob('steps_*/index.json'), reverse=True):
        index = read_json(batch, {})
        clips = []
        for row in index.get('rollouts', []):
            rank = row['rank']
            name = f'rank_{rank:02d}.mp4'
            if (batch.parent/name).is_file():
                clips.append(dict(rank=rank, success=row['success'], lift=row['best_lift_m']*1000,
                                  end=index['end_step'], url=f'/media/fast-grasp/{variant}/{origin}/{batch.parent.name}/{name}'))
        if clips:
            return clips
    return []


def snapshot(root):
    session = session_paths(root)
    if not session:
        return dict(available=False)
    meta, active, previous = session
    runs = {}
    for variant in ('cnn', 'dino'):
        run, old = active/variant, previous/(variant+'_seed39')
        state = read_json(run/'progress.json', dict(phase='starting', steps=meta['start_steps']))
        rc = active/(variant+'.exit')
        if rc.exists() and rc.read_text().strip() != '0':
            state['phase'] = 'failed'
        elif state['phase'] in ('training', 'starting') and time()-state.get('updated', meta['created']) > 180:
            state['phase'] = 'stale'
        rows = episodes(run/'monitor.csv')
        evaluation = read_json(run/'after_deterministic.json')
        eval_step = meta['start_steps'] + meta['added_steps']
        if not evaluation:
            evaluation = read_json(run/'before_deterministic.json') or read_json(old/'after_deterministic.json', [])
            eval_step = meta['start_steps']
        frame = run/'frame.jpg'
        runs[variant] = dict(**state, recent=metrics(rows[-100:]), episodes=len(rows),
                             trend=[dict(episode=i+len(rows[i:i+32]), **metrics(rows[i:i+32]))
                                    for i in range(0, len(rows), 32)],
                             frame=frame.stat().st_mtime_ns//1_000_000 if frame.is_file() else None,
                             evaluation=dict(n=len(evaluation), held=sum(r['success'] for r in evaluation), steps=eval_step),
                             clips=clips_for(run, variant, 'current') or clips_for(old, variant, 'prior'))
    return dict(available=True, start=meta['start_steps'], target=meta['start_steps']+meta['added_steps'],
                session=meta['session'], updated=time(), runs=runs)


def media(root, route):
    match = re.fullmatch(r'/media/fast-grasp/(cnn|dino)/(frame\.jpg|'
                         r'(current|prior)/(steps_\d+_\d+)/(rank_0[1-4]\.mp4))', route)
    if not match:
        return None
    session = session_paths(root)
    if not session:
        return None
    _, active, previous = session
    variant, resource, origin, batch, name = match.groups()
    run = previous/(variant+'_seed39') if origin == 'prior' else active/variant
    path = run/'frame.jpg' if resource == 'frame.jpg' else run/'best_rollouts'/batch/name
    return path if path.resolve().is_relative_to((previous if origin == 'prior' else active).resolve()) else None
