"""Offline RGB-D replay through the deployed tracker. Never opens ROS, CAN or a camera."""
import argparse
import json
import logging
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from sim.piper_fast_grasp import student_right as live
from sim.piper_fast_grasp import topcam_deploy
from student_feedback import JointTimeline, JOINT_IDS


def replay(path, tracker, ctrl, camera):
    # MuJoCo renders an ideal pinhole image, already in the rectified color grid.
    with np.load(path) as record:
        rgb, depth = record['rgb'], record['depth']
        steps, expected = record['steps'], record['estimates']
    with np.load(path.with_name(path.name.removeprefix('vision-'))) as trace:
        qpos, dt = trace['qpos'], float(trace['dt'])
    if dt != .01 or steps[0] != 0 or steps[-1] > len(qpos):
        raise ValueError('Expected a 100 Hz Student trajectory')
    timeline = JointTimeline()
    fk = live.CameraFeedback(ctrl.env, timeline)
    search = live.BlackCubeSearch(camera.area, camera.K)
    transform = camera.area.base_from_camera
    predicted = 0
    errors, times = [], []
    last_tip = None
    for i, (color, z, step, reference) in enumerate(zip(rgb, depth, steps, expected, strict=True)):
        # The final visual hold decision does not issue another motor target.
        if step == len(qpos):
            break
        stamp = 10.+int(step)*dt
        q = qpos[step]
        values = np.rint(np.rad2deg(q[ctrl.env.qa])*1000).astype(int)
        for j, ident in enumerate(JOINT_IDS):
            timeline.append(ident, stamp, tuple(values[2*j:2*j+2]))
        width = np.clip(q[-2]-q[-1], 0., .1)
        timeline.append(0x2A8, stamp, (round(width*1e6),))
        frame = live.TrackedFrame(i, stamp, color[:, :, ::-1].copy(), z)
        if i == 0:
            mask = search.candidate(frame.image, z)
            if mask is None:
                raise ValueError('No cube mask')
            T = tracker.estimate_pose(frame.image, z, camera.K, mask)
            search.verify(T, mask, z)
            previous = live.policy_pose(T, transform, None, live.CUBE_SYMMETRIES)
        start = perf_counter()
        previous, last_tip = live.track_frame(tracker, frame, camera.K, transform, previous, last_tip, fk)
        times.append(1000*(perf_counter()-start))
        predicted += int(frame.predicted_shift is not None)
        errors.append(1000*np.linalg.norm(previous[:3]-reference[:3]))
    if not predicted or not np.isfinite(errors).all():
        raise ValueError('No valid motion prediction')
    print(json.dumps(dict(trace=path.name, frames=len(errors), predicted=predicted,
                          max_xyz_difference_mm=float(max(errors)), tracking_p95_ms=float(np.percentile(times, 95)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path, nargs='+')
    args = parser.parse_args()
    _, ctrl, camera = topcam_deploy.load('student', live.DEFAULT_MESH)
    with tempfile.TemporaryDirectory(prefix='topcam-replay-') as tmp:
        tracker = live.Tracker(live.DEFAULT_MESH, tmp, tracking_iterations=1)
        logging.disable(logging.INFO)
        for path in args.recordings:
            replay(path, tracker, ctrl, camera)


if __name__ == '__main__':
    main()
