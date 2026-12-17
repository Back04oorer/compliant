"""Replay aligned camera frames in the installed package. No device access."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from sim.piper_fast_grasp.produce_camera import CameraView, PreviewModels
from sim.piper_fast_grasp.produce_camera_gpu import BatchTracker


def replay(path, m, batch, start, real):
    if real:
        from sim.piper_fast_grasp.produce_recovery_loop import FreshView

        locks = FreshView()
    view = CameraView(m, batch)
    with np.load(path) as f:
        rgb, depth, stamps = f["rgb"], f["z"], f["t"]
        np.testing.assert_array_equal(m.K, f["K"].astype(m.K.dtype))
        np.testing.assert_array_equal(m.base, f["base"].astype(m.base.dtype))
        scale = float(f["scale"])
    counts = Counter()
    worst = run = 0
    poses = []
    ready = 0
    elapsed = []
    for frame, t in enumerate(stamps):
        i = (frame + start) % len(stamps)
        tic = perf_counter()
        marks, _ = view.track(rgb[i], depth[i].astype(np.float32) * scale, t)
        dt = perf_counter() - tic
        elapsed.append(dt)
        if real:
            locks.update(view, t, t + dt)
            ready += int(locks.latest is not None)
        if "banana" in view.poses:
            q = view.poses["banana"]
            poses.append([*q[:3, 3] * 1000, np.degrees(np.arctan2(q[1, 0], q[0, 0]))])
            run = 0
        else:
            run += 1
            worst = max(worst, run)
        counts.update([next((x[2] for x in marks if "banana-" in x[2]), "miss")])
    total = len(stamps)
    print(
        json.dumps(
            {
                "clip": path.parent.name,
                "start": start,
                "frames": total,
                "counts": counts,
                "3d": len(poses),
                "max_gap": worst,
                "ready": ready if real else None,
                "xyz_mm_yaw_deg_std": np.std(poses, axis=0).round(3).tolist()
                if poses
                else None,
                "p95_ms": round(1000 * np.percentile(elapsed[1:], 95), 2),
            }
        ),
        flush=True,
    )
    # No image or depth support must drop all current poses.
    view.track(
        np.zeros_like(rgb[0]),
        np.zeros_like(depth[0], dtype=np.float32),
        stamps[-1] + 0.1,
    )
    if view.poses:
        raise AssertionError("unexpected stale pose")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--real-package", action="store_true")
    p.add_argument("--starts", type=int, nargs="+", default=[0])
    args = p.parse_args()
    with np.load(args.clips[0]) as src:
        models = PreviewModels(src["K"], src["base"])
    tracker = BatchTracker(models)
    for clip in args.clips:
        for start in args.starts:
            replay(clip, models, tracker, start, args.real_package)
