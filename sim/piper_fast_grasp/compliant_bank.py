"""Cache states reached by the frozen prior and unpushed XY or XYZ references for GPU PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .compliant_eval import BASE
from .compliant_policy import ENTRY
from .mit_fp_vision import FIT, GRIPPER
from .mit_ppo import Sampler
from .mit_student import MitStudent, TOPCAM_SCENE, digest, load
from .student_trial import mit_waypoint

REFERENCE_STEPS = 96


def initialize(base, library):
    global env, ctrl
    Sampler.gripper_config = GRIPPER
    env = Sampler(library, 100, TOPCAM_SCENE)
    env.apply_arm_fit(json.loads(FIT.read_text())['parameters'])
    env.delayed_gripper()
    ctrl = MitStudent(load(base), env)
    if not ctrl.actor.centered or not ctrl.actor.lift_feedback:
        raise ValueError('Expected centered TopCam lift feedback')


def record(seed, xyz=False, starts=None):
    e = env
    ctrl.progress = None
    bias = np.random.default_rng(seed+500000).uniform(-.002, .002, 2)
    e.reset(seed=seed, options={'bias_xy': bias})
    pose = e.seen.astype(float)
    pose[:2] += bias
    state, trace = None, []
    while e.steps < 280 and not e.done:
        q, width = e.feedback()
        feedback = SimpleNamespace(q=q, width=width)
        try:
            action, goal, _ = ctrl.predict(feedback, pose)
        except ValueError as exc:
            if '空夹' not in str(exc):
                raise
            break
        tip = ctrl.pending.previous
        enter = tip[2]-e.surface < ENTRY if starts is None else e.steps == starts[seed]
        if state is None and enter:
            history = ctrl.progress or ctrl.pending
            state = dict(seed=seed, q=e.data.qpos.copy(), v=e.data.qvel.copy(),
                         warm=e.data.qacc_warmstart.copy(), xy=history.xy, yaw=history.yaw,
                         previous=history.previous, minimum=history.min_height,
                         jaw=e.jaw_target, queue=list(e.jaw_queue), command=e.target[-1], start=e.steps)
        if state is not None:
            trace.append(tip[:3 if xyz else 2].copy())
            if len(trace) == REFERENCE_STEPS+1:
                break
        ctrl.accept()
        e.target = mit_waypoint(goal, e.target, feedback, .01, fast_close=True)
        e.step(action)
    if state is not None:
        state.update(reference=np.pad(trace, ((0, REFERENCE_STEPS+1-len(trace)), (0, 0)), mode='edge'),
                     length=len(trace))
    return state


def approach_starts(bank, first, count, base, library):
    """Sample snapshots at departure, during travel, or at the old 85 mm crossing."""
    with np.load(bank) as old:
        if (str(old['base']), str(old['fit']), str(old['library'])) != (digest(base), digest(FIT), digest(library)):
            raise ValueError('Incompatible approach timing bank')
        crossing = dict(zip(old['seed'], old['start'], strict=True))
    result = {}
    for seed in range(first, first+count):
        last = int(crossing[seed])
        rng = np.random.default_rng([seed, 414])
        draw = rng.random()
        result[seed] = 0 if draw < .20 else int(rng.integers(last+1)) if draw < .60 else last
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=8192)
    parser.add_argument('--first', type=int, default=410000)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--xyz', action='store_true')
    parser.add_argument('--approach-from', type=Path, help='Use entry times from a matching 85 mm bank')
    args = parser.parse_args()
    if args.output.exists() or args.count < 1:
        parser.error('Use a fresh output and positive count')
    starts = None
    if args.approach_from:
        if not args.xyz:
            parser.error('Full approach requires --xyz')
        starts = approach_starts(args.approach_from, args.first, args.count, args.base, args.library)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'), initializer=initialize,
                             initargs=(args.base, args.library)) as pool:
        collect = partial(record, xyz=args.xyz, starts=starts)
        records = [r for r in pool.map(collect, range(args.first, args.first+args.count), chunksize=8) if r]
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    if starts is not None:
        with np.load(args.approach_from) as old:
            crossing = dict(zip(old['seed'], old['start'], strict=True))
        data['crossing'] = np.array([crossing[seed] for seed in data['seed']])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data, base=digest(args.base), fit=digest(FIT), library=digest(args.library))
    print('Entered approach', len(records), '/', args.count, 'entry steps', np.percentile(data['start'], [0,50,100]))


if __name__ == '__main__':
    main()
