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


def surface_pixels(transform, rgb, depth, K):
    """Check the visible surfaces of a 40 mm black cube against this RGB-D frame.

    Use the first intersection of each camera ray with the oriented cube.
    A nearer object may mask part of it. Background behind the predicted
    surface and inconsistent colours count against the hypothesis.
    """
    center, rotation = transform[:3, 3], transform[:3, :3]
    if not np.isfinite(transform).all() or center[2] < .08:
        return 0
    corners = np.indices((2, 2, 2)).reshape(3, -1).T*.040-.020
    image = (corners @ rotation.T+center) @ K.T
    uv = image[:, :2]/image[:, 2:]
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int)+1, depth.shape[::-1])
    if x1-x0 < 8 or y1-y0 < 8:
        return 0
    v, u = np.mgrid[y0:y1, x0:x1]
    rays = np.stack(((u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)), -1) @ rotation
    rays = np.where(np.abs(rays) < 1e-9, 1e-9, rays)
    offset = center @ rotation
    a, b = (offset-.020)/rays, (offset+.020)/rays
    near = np.minimum(a, b).max(-1)
    far = np.maximum(a, b).min(-1)
    observed = depth[y0:y1, x0:x1]
    visible = (near > 0) & (far-near > .003) & (observed >= near-.006)
    dark = rgb[y0:y1, x0:x1].max(-1) <= 85
    match = visible & dark & (np.abs(observed-near) < .0035)
    count = int(match.sum())
    if (count < max(80, .60*visible.sum()) or np.ptp(u[match]) < 7 or np.ptp(v[match]) < 7):
        return 0
    return count


class SurfaceTracker(TopCamTracker):
    """Simulation only. Check the rim if the central patch is occluded."""
    def verify_track(self, transform, rgb, depth):
        self.support = 0
        try:
            super().verify_track(transform, rgb, depth)
        except ValueError:
            self.support = surface_pixels(transform, rgb, depth, self.K)
            if not self.support:
                raise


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
        record = dict(step=step, estimate=pose.tolist(), track_ms=ms)
        if getattr(tracker, 'support', 0):
            # Offline diagnostic only, after acceptance. Never feed truth into tracking.
            record.update(surface_pixels=tracker.support,
                          diagnostic_error_mm=float(1000*np.linalg.norm(pose[:3]-env.data.xpos[env.box_body])))
        frames.append(record)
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
