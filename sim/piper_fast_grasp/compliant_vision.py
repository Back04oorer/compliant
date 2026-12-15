"""Test the pulse experiment using simulated TopCam RGB-D and actual FoundationPose tracking."""
import argparse
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from .compliant_eval import BASE, CASES, Pulse, controller, policy_arguments, policy_id, summary
from .mit_fp_vision import TopCamTracker, jaw_center, plant
from .mit_student import digest
from .mit_tracking import predict_seed
from .mit_trial_eval import trial_episode
from .run_record import write_json


def camera_source(env, tracker, frames):
    last_tip = None

    def camera(step):
        nonlocal last_tip
        if step == 0:
            initial = tracker.acquire()
            last_tip, _ = jaw_center(env)
            frames.append(dict(step=step, **initial))
            return np.array(initial['estimate'])
        previous = tracker.estimator.pose_last
        tip, width = jaw_center(env)
        tracker.estimator.pose_last, displacement = predict_seed(
            previous, tracker.transform[:3, :3], last_tip, tip, width)
        try:
            pose, ms = tracker.estimate(displacement=displacement)
        except ValueError as error:
            tracker.estimator.pose_last = previous
            frames.append(dict(step=step, error=str(error)))
            return None
        last_tip = tip
        frames.append(dict(step=step, estimate=pose.tolist(), track_ms=ms))
        return pose
    return camera


def evaluate(args):
    e = plant()
    e.delayed_gripper()
    ctrl = controller(args.base, args.policy, e)
    e.reset(seed=0)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    report = dict(base=digest(args.base), policy=policy_id(args.policy),
                  mujoco=mujoco.__version__, rows=rows)
    with mujoco.Renderer(e.model, height=480, width=640) as renderer:
        tracker = TopCamTracker(e, renderer, args.output)
        for seed in range(args.first, args.first+args.count):
            clean = []
            for case in args.cases:
                frames = []
                pulse = Pulse(e, case, seed)
                with patch.object(e, 'step', pulse.step):
                    row = trial_episode(e, ctrl, dict(seed=seed), camera=camera_source(e, tracker, frames))
                if case == 'clean':
                    clean = pulse.tips
                row.update(**pulse.report(clean), layout=e.initial_box_xy_yaw, grasp=e.first_grasp_s,
                           lift=e.first_height_s, frames=frames, table=e.table_touch, top=e.top_touch,
                           options=getattr(ctrl, 'options', []) if row['started'] else [])
                rows.append(row)
                report['summary'] = summary(rows)
                write_json(args.output/'trials.json', report)
                print(seed, case, len(frames), row.get('error', row['success']), flush=True)
    print(report['summary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    policy_arguments(parser)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first', type=int, default=317000)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=['clean', 'low10', 'long'])
    args = parser.parse_args()
    if args.count < 1:
        parser.error('Use a positive count')
    evaluate(args)
