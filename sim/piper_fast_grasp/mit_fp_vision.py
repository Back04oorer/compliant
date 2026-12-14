"""Real FoundationPose on simulated TopCam RGB-D. Only the teacher sees simulator poses."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np

from .foundation_pose import BoxTracker, policy_pose
from .mit_student import FIT_SHA256, TOPCAM_SCENE, digest, tip_kinematics
from .run_record import write_json
from .train_mit_student import Plant

ROOT = Path(__file__).resolve().parents[2]
FIT = ROOT/'outputs/mit_sysid/next_20261214_121443/fit.json'
GRIPPER = ROOT/'outputs/mit_sysid/grasp_open_first_121443/legion/student_right_gripper.json'
SPLITS = {'train': (310000, 384), 'validation': (311000, 64), 'test': (312000, 96)}
TRACKING_SPLITS = {**SPLITS, 'fresh': (313000, 48)}


def plant():
    if (digest(FIT) != FIT_SHA256 or
            digest(GRIPPER) != 'd05791e973fd6bf27ffe502670bd15bfb400c58007e0788b98ca1b1c46f8b213'):
        raise ValueError('MIT fit or gripper calibration changed')
    env = Plant(100, TOPCAM_SCENE, gripper_config=GRIPPER)
    env.apply_arm_fit(json.loads(FIT.read_text())['parameters'])
    return env


class TopCamTracker(BoxTracker):
    """Same RGB-D black-cube search, pose registration and 1-iteration tracking as Legion."""
    def __init__(self, env, renderer, directory):
        from black_cube import BlackCubeSearch, depth_support
        from workspace_overlay import TrainingWorkspace
        super().__init__(env, renderer, 'grasp_top', directory)
        self.estimator.diameter = float(self.estimator.diameter)
        self.K = self.K.astype(np.float32)
        self.transform = self.world_from_camera()
        intr = SimpleNamespace(fx=self.K[0, 0], fy=self.K[1, 1], ppx=self.K[0, 2], ppy=self.K[1, 2])
        self.area = TrainingWorkspace(self.transform, np.r_[env.layout_center, env.surface+.020],
                                      np.array([.050, .090]), intr)
        self.search = BlackCubeSearch(self.area, self.K)
        self.depth_support = depth_support
        logging.disable(logging.INFO)

    def estimate(self, initial=False, *, displacement=None):
        rgb, depth = self.render_rgbd()
        start = perf_counter()
        if initial:
            self.previous = self.estimator.pose_last = None
            # A static reset frame replaces the three-frame stability wait. No geom IDs.
            mask = self.search.candidate(rgb[:, :, ::-1].copy(), depth)
            if mask is None:
                raise ValueError('No unique RGB-D cube mask')
            T = self.estimator.register(K=self.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
            self.search.verify(T, mask, depth)
        else:
            T = self.estimator.track_one(rgb=rgb, depth=depth, K=self.K, iteration=1)
            self.depth_support(T, depth, self.K)
        if self.estimator.pose_last is None:
            raise ValueError('No FoundationPose registration')
        prev = self.previous
        pose = policy_pose(T, self.transform, None if prev is None else prev[3:], self.symmetries)
        if prev is not None:
            expected = prev[:3] if displacement is None else prev[:3]+displacement
            if np.linalg.norm(pose[:3]-expected) > .035:
                raise ValueError('Tracking residual over 35 mm')
        self.previous = pose
        return pose, 1000*(perf_counter()-start)

    def acquire(self):
        # As in the command preview, consume the first tracked estimate after registration.
        _, registration = self.estimate(initial=True)
        pose, tracking = self.estimate()
        return dict(estimate=pose.tolist(), register_ms=registration, track_ms=tracking)


def capture(directory):
    directory.mkdir(parents=True, exist_ok=True)
    env = plant()
    env.reset(seed=0)
    with mujoco.Renderer(env.model, height=480, width=640) as renderer:
        tracker = TopCamTracker(env, renderer, directory)
        for split, (start, count) in SPLITS.items():
            path = directory/f'{split}.json'
            records = []
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['scene'] != digest(env.scene) or saved['mujoco'] != mujoco.__version__:
                    raise ValueError('Changed capture configuration')
                records = saved['records']
                if [r['seed'] for r in records] != list(range(start, start+len(records))):
                    raise ValueError('Unexpected capture seeds')
            for seed in range(start+len(records), start+count):
                env.reset(seed=seed, options={'bias_xy': [0., 0.]})
                row = dict(seed=seed, truth=env.seen.tolist())
                try:
                    row.update(tracker.acquire())
                except ValueError as error:
                    row['failure'] = str(error)
                records.append(row)
                if len(records) % 16 == 0 or len(records) == count:
                    write_json(path, dict(scene=digest(env.scene), mujoco=mujoco.__version__, records=records))
                    print(split, len(records), 'registered', sum('estimate' in r for r in records), flush=True)


def jaw_center(env):
    q, width = env.feedback()
    env.reference.qpos[env.qa] = q
    env.reference.qpos[env.fingers] = [width/2, -width/2]
    tip_kinematics(env)
    return env.reference.site_xpos[env.tip].copy(), width


def motion_seed(previous, rotation, delta, width):
    """Shift only the refiner's initial guess during lift. Never publish this as a measurement."""
    if delta[2] <= 0 or not .035 <= width <= .045:
        return previous
    guess = previous.clone()
    guess[..., :3, 3] += guess.new_tensor(rotation.T @ delta)
    return guess


def tracking_summary(rows):
    good = [row for row in rows if row['success']]
    return dict(total=len(rows), started=sum(row['started'] for row in rows),
                measured=sum(row['measured_s'] is not None for row in rows), passed=len(good),
                table=sum(bool(row['table']) for row in rows), top=sum(bool(row['top']) for row in rows),
                median_lift_s=float(np.median([row['lift'] for row in good])) if good else None,
                median_measured_s=float(np.median([row['measured_s'] for row in good])) if good else None)


def evaluate(directory, checkpoint, count, *, predict=False, residual=False, split='test'):
    from .mit_student import MitStudent, load
    from .mit_trial_eval import trial_episode
    from .timed_eval import timings
    first, size = TRACKING_SPLITS[split]
    if count is None:
        count = size
    if not 1 <= count <= size:
        raise ValueError('Choose a prefix of the held-out set')
    directory.mkdir(parents=True, exist_ok=True)
    env = plant()
    env.reset(seed=0)
    ctrl = MitStudent(load(checkpoint), env)
    report = dict(checkpoint=digest(checkpoint), scene=digest(env.scene), mujoco=mujoco.__version__,
                  predict=predict, residual=residual, split=split, rows=[])
    with mujoco.Renderer(env.model, height=480, width=640) as renderer:
        tracker = TopCamTracker(env, renderer, directory)
        for seed in range(first, first+count):
            frames = []
            last_tip = None

            def camera(step):
                nonlocal last_tip
                if not step:
                    initial = tracker.acquire()
                    last_tip, _ = jaw_center(env)
                    frames.append(dict(step=step, **initial))
                    return np.array(initial['estimate'])
                # Match the preview's retry from the last validated registration.
                previous = tracker.estimator.pose_last
                tip, width = jaw_center(env)
                displacement = None
                if predict:
                    tracker.estimator.pose_last = motion_seed(previous, tracker.transform[:3, :3],
                                                              tip-last_tip, width)
                    if residual and tracker.estimator.pose_last is not previous:
                        displacement = tip-last_tip
                try:
                    pose, ms = tracker.estimate(displacement=displacement)
                except ValueError as error:
                    tracker.estimator.pose_last = previous
                    frames.append(dict(step=step, error=str(error)))
                    return None
                frames.append(dict(step=step, estimate=pose.tolist(), track_ms=ms))
                last_tip = tip
                return pose

            row = trial_episode(env, ctrl, dict(seed=seed), camera=camera)
            row.update(table=env.table_touch, top=env.top_touch, frames=frames,
                       lift=timings(env)['first_20cm_s'] if env.samples else None)
            report['rows'].append(row)
            report['summary'] = tracking_summary(report['rows'])
            write_json(directory/'trials.json', report)
            print(seed, len(frames), row.get('error', row['success']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--residual', action='store_true', help='Check jumps relative to predicted jaw motion')
    parser.add_argument('--split', choices=('validation', 'test', 'fresh'), default='test')
    parser.add_argument('--count', type=int)
    args = parser.parse_args()
    if args.evaluate:
        if args.residual and not args.predict:
            parser.error('--residual needs --predict')
        evaluate(args.directory, args.evaluate, args.count, predict=args.predict,
                 residual=args.residual, split=args.split)
    else:
        capture(args.directory)
