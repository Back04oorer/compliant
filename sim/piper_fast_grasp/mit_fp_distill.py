"""Distill the frozen TopCam PPO from true poses to FoundationPose observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .mit_fp_vision import ROOT, SPLITS, plant
from .mit_ppo import UNITS, save
from .mit_student import (FEATURES, MIT_SCENES, TOPCAM_SCENE, MitStudent, digest, load, wide_workspace)
from .run_record import record_run, write_json, write_status
from .student_trial import jaw_gap_limit, mit_waypoint
from .timed_eval import timings

TEACHER = ROOT/'outputs/pose_student/mit_ppo_topcam_20261214_100hz_mj410_06/paired/student.pt'
TEACHER_SHA = '48af9efe5c11bea53e05f8bc49d7180fcf611221facc0f8fe06ab3ed8c789020'


def cases(folder, split, *, wide=False, centered=False):
    start, count = SPLITS[split]
    cache = json.loads((folder/f'{split}.json').read_text())
    if (cache.get('wide', False) != (wide or centered) or cache.get('centered', False) != centered
            or cache['scene'] != digest(MIT_SCENES[TOPCAM_SCENE]) or cache['mujoco'] != mujoco.__version__
            or [row['seed'] for row in cache['records']] != list(range(start, start+count))):
        raise ValueError('Incomplete or mismatched FoundationPose cache')
    return cache['records']


def initialize():
    global env, actors
    torch.set_num_threads(1)
    env, actors = plant(), {}


def episode(job):
    row, checkpoint, oracle, collect = job
    if checkpoint not in actors:
        actors[checkpoint] = load(checkpoint)
    return rollout(env, row, actors[checkpoint], oracle, collect)


def rollout(p, row, actor, oracle, collect):
    """Pair the two pose sources on identical feedback, including learner-visited states."""
    result = dict(seed=row['seed'], success=False, started=False, steps=0)
    if 'estimate' not in row and (collect or not oracle):
        return dict(result, error=row['failure']), None
    if getattr(actor, "wide", False):
        wide_workspace(p, centered=actor.centered)
    p.reset(seed=row['seed'], options={'bias_xy': [0., 0.]})
    if not np.allclose(p.seen, row['truth'], atol=1e-6, rtol=0):
        raise ValueError('Scene reset does not match RGB-D capture')
    truth = p.seen.astype(float)
    # The MIT actor latches object XY/yaw on its first accepted action. No later
    # camera frames or simulated object measurements enter these student features.
    pose = truth if oracle else np.asarray(row['estimate'])
    if collect:
        other_pose = np.asarray(row['estimate']) if oracle else truth
        other = MitStudent(actor, p)
    ctrl = MitStudent(actor, p)
    area = SimpleNamespace(center=np.r_[p.layout_center, p.surface+.020], half_span=p.layout_half_span)
    pairs = []
    while not p.done and (not collect or p.steps < 288):
        q, width = p.feedback()
        state = SimpleNamespace(q=q, width=width, qd=p.data.qvel[p.dofs])
        try:
            action, desired, tips = ctrl.predict(state, pose)
            target = mit_waypoint(desired, p.target, state, min(ctrl.period, p.period), fast_close=ctrl.fast_close)
            ctrl.check(state, pose, target, tips, area, pose if p.steps else None)
            if (abs(target[7]-width) > jaw_gap_limit(target[7], width, fast_close=ctrl.fast_close)
                    or not 0. <= target[7] <= .1):
                raise ValueError('Gripper bridge bounds')
        except ValueError as exc:
            result['error'] = str(exc)
            break
        if collect:
            alt = other.observe(state, other_pose)
            pairs.append((alt, ctrl.features) if oracle else (ctrl.features, alt))
            other.accept()
        ctrl.accept()
        p.target = target
        p.step(action)
    result.update(steps=p.steps, started=p.steps > 0, table=p.table_touch, top=p.top_touch)
    if p.samples:
        stats = timings(p)
        finish = stats['stationary_finish_s']
        result.update(lift=stats['first_20cm_s'], finish=finish,
                      success=bool(finish is not None and 'error' not in result and not p.table_touch and not p.top_touch))
    return result, np.asarray(pairs, np.float32).reshape(-1, 2, FEATURES) if collect else None


def summarize(rows):
    good = [r for r in rows if r['success']]
    return dict(total=len(rows), started=sum(r['started'] for r in rows), passed=len(good),
                table=sum(bool(r.get('table')) for r in rows), top=sum(bool(r.get('top')) for r in rows),
                median_lift_s=float(np.median([r['lift'] for r in good])) if good else None,
                median_finish_s=float(np.median([r['finish'] for r in good])) if good else None)


def batch(pool, rows, checkpoint, out, name, *, oracle=False, collect=False):
    jobs = [(row, checkpoint, oracle, collect) for row in rows]
    results, pairs = zip(*pool.map(episode, jobs))
    report = summarize(results)
    write_json(out/f'{name}.json', dict(summary=report, rows=results))
    print(name, report, flush=True)
    if collect:
        return torch.from_numpy(np.concatenate([p for p in pairs if p is not None]))
    return report


def labels(teacher, pairs):
    # Student input is always column 0 (estimated pose), even during DAgger.
    with torch.no_grad():
        return pairs[:, 0].contiguous(), teacher(pairs[:, 1]).detach()


def error(actor, x, y):
    # Jaw logits outside [-1, 1] have identical physical opening commands.
    pred = actor(x)
    residual = torch.cat([pred[:, :4]-y[:, :4], pred[:, 4:].clamp(-1, 1)-y[:, 4:].clamp(-1, 1)], 1)
    return residual/residual.new_tensor(UNITS)


def fit(actor, dataset, epochs):
    x, y = dataset
    optimizer = torch.optim.Adam(actor.parameters(), lr=2e-5)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device).split(512):
            # Robust to a cube crossing the equivalent 90-degree yaw branch.
            diff = error(actor, x[idx], y[idx])
            loss = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.025)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def action_metrics(teacher, student, pairs):
    x, y = labels(teacher, pairs)
    report = dict(samples=len(x))
    for name, actor in [('direct', teacher), ('distilled', student)]:
        diff = actor(x)-y
        report[name] = dict(normalized_rmse=error(actor, x, y).square().mean().sqrt().item(),
                            xyz_mm=1000*diff[:, :3].abs().mean().item(), yaw_rad=diff[:, 3].abs().mean().item())
    return report


def run(pool, directory, output, epochs, checkpoint_path=TEACHER, expected_sha=TEACHER_SHA):
    if digest(checkpoint_path) != expected_sha:
        raise ValueError('Frozen teacher digest mismatch')
    teacher = load(checkpoint_path).requires_grad_(False)
    student = load(checkpoint_path).train()
    workspace = dict(wide=teacher.wide, centered=teacher.centered)
    train, val = (cases(directory, split, **workspace) for split in ('train', 'validation'))
    x_val, y_val = labels(teacher, batch(pool, val, checkpoint_path, output, 'val_teacher', oracle=True, collect=True))
    examples, scores = [], []
    checkpoint = checkpoint_path
    for i, name in enumerate(('teacher', 'dagger')):
        write_status(output, name, sum(map(len, examples)))
        examples.append(batch(pool, train, checkpoint, output, name, oracle=i == 0, collect=True))
        x, y = labels(teacher, torch.cat(examples))
        write_status(output, 'fit_'+name, len(x))
        fit(student, (x, y), epochs)
        checkpoint = output/f'{name}_student.pt'
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        payload.update(algorithm='FoundationPose distillation', teacher_sha256=expected_sha,
                       teacher_steps=payload.pop('steps'), samples=len(x), stage=name, actor=student.state_dict())
        save(checkpoint, payload)
        metrics = batch(pool, val, checkpoint, output, 'val_'+name+'_student')
        with torch.no_grad():
            loss = float(error(student, x_val, y_val).square().mean().sqrt())
        scores.append(dict(file=checkpoint.name, normalized_rmse=loss, **metrics))
        write_json(output/'validation.json', scores)
    chosen = max(scores, key=lambda s: (s['passed'], -s['table'], -s['top'], -s['normalized_rmse']))
    final = output/'student.pt'
    final.write_bytes((output/chosen['file']).read_bytes())
    write_status(output, 'test', len(x), selected=chosen['file'])
    test = cases(directory, 'test', **workspace)
    results = dict(selected=chosen['file'], student_sha256=digest(final), samples=list(map(len, examples)))
    for name, checkpoint in [('oracle', checkpoint_path), ('direct_fp', checkpoint_path), ('student_fp', final)]:
        results[name] = batch(pool, test, checkpoint, output, name, oracle=name == 'oracle')
    pairs = batch(pool, test, checkpoint_path, output, 'teacher_test_states', oracle=True, collect=True)
    write_json(output/'actions.json', action_metrics(teacher, load(final), pairs))
    write_json(output/'results.json', results)
    write_status(output, 'finished', len(x), **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('poses', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--wide-teacher', type=Path, help='Frozen TopCam PPO export for either expanded workspace')
    args = parser.parse_args()
    source = args.wide_teacher or TEACHER
    sha = digest(source) if args.wide_teacher else TEACHER_SHA
    centered = False
    if args.wide_teacher:
        saved = torch.load(source, map_location="cpu", weights_only=True)
        teacher = load(source)
        if saved.get("algorithm") != "PPO" or not teacher.wide:
            parser.error("--wide-teacher requires a wide PPO checkpoint")
        centered = teacher.centered
    torch.manual_seed(121406)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = dict(teacher_sha256=sha, wide=bool(args.wide_teacher), centered=centered,
               seed=121406, epochs=args.epochs, mujoco=mujoco.__version__,
               poses={k: digest(args.poses/f'{k}.json') for k in SPLITS}, control_hz=100, scene=TOPCAM_SCENE)
    with record_run(args.output, cfg, source):
        write_json(args.output/'config.json', cfg)
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
            run(pool, args.poses, args.output, args.epochs, source, sha)


if __name__ == '__main__':
    main()
