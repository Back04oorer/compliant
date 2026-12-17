"""Replay raw aligned sensor captures and controlled partial occlusion in FP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from sim.piper_fast_grasp.produce_camera import CameraView, PreviewModels
from sim.piper_fast_grasp.produce_vision import detections


def stress(image, depth, mask, fraction, side):
    # A foreground surface 90 mm closer than the original measurements.
    y, x = np.nonzero(mask)
    u = y if side in ("top", "bottom") else x
    if side in ("bottom", "right"):
        u = -u
    blocked = np.zeros_like(mask)
    chosen = u <= np.percentile(u, fraction * 100)
    blocked[y[chosen], x[chosen]] = True
    import cv2

    blocked = cv2.dilate(blocked.astype("uint8"), np.ones((5, 5), np.uint8)).astype(
        bool
    )
    image, depth = image.copy(), depth.copy()
    image[blocked] = 38
    depth[blocked] -= 0.09
    return image, depth, float((mask & blocked).sum() / mask.sum())


def sequence(path, mode, k, base):
    with np.load(path) as data:
        rgb = data["rgb"]
        depth = data["z" if "z" in data else "depth"].astype(np.float32) * float(
            data["scale"]
        )
        stamps = data["t"] if "t" in data else np.arange(len(rgb)) / 30
    if mode == "clean":
        for frame in range(len(rgb)):
            yield frame, rgb[frame], depth[frame], float(stamps[frame]), None, None, 0.0
        return
    for name in ("banana", "carrot", "lemon"):
        for side in ("top", "bottom", "left", "right"):
            fractions = (
                [0.0] * 6
                + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.0, 0.65, 0.4, 0.2]
                + [0.0] * 8
            )
            for j, f in enumerate(fractions):
                i = j % len(rgb)
                im, z = rgb[i], depth[i]
                mask = detections(im, z, k, base, preview=True).get(name)
                if mask is None:
                    break
                if f:
                    im, z, f = stress(im, z, mask[0], f, side)
                yield j, im, z, j / 30, name, side, f


def run(args):
    from sim.piper_fast_grasp.produce_camera_gpu import BatchTracker

    with np.load(args.paths[0]) as data:
        k = data["K"]
        base = data["base" if "base" in data else "T"]
    model = PreviewModels(k, base)
    batch = BatchTracker(model)
    if args.preview:
        cls = CameraView
    else:
        from scripts.produce_efficiency.planar import TableView
        from sim.piper_fast_grasp.produce_recovery_loop import FreshView

        cls = TableView
    with open(args.out, "w") as out:
        for path in args.paths:
            for mode in ["clean"] if args.clean else ["clean", "stress"]:
                for idx, rgb, depth, t, target, side, covered in sequence(
                    path, mode, k, base
                ):
                    if idx == 0:
                        view = cls(model, batch)
                        if not args.preview:
                            locks = FreshView()
                    begin = perf_counter()
                    marks, _ = view.track(rgb, depth, t)
                    duration = perf_counter() - begin
                    lock = None
                    if not args.preview:
                        locks.update(view, t, t + duration)
                        if locks.latest is not None:
                            lock = locks.latest.name
                    pos = {
                        n: [
                            *np.round(p[:3, 3] * 1000, 3),
                            float(np.degrees(np.arctan2(p[1, 0], p[0, 0]))),
                        ]
                        for n, p in view.poses.items()
                    }
                    row = {
                        "path": path.name
                        if path.name != "desk.npz"
                        else path.parent.name,
                        "mode": mode,
                        "i": idx,
                        "t": t,
                        "target": target,
                        "side": side,
                        "covered": covered,
                        "ms": 1000 * duration,
                        "lock": lock,
                        "pose": pos,
                        "labels": view.labels,
                        "ids": view.count,
                        "why": view.rejections,
                        "marks": marks,
                    }
                    print(
                        json.dumps(
                            row,
                            default=lambda a: np.asarray(a).tolist(),
                            allow_nan=False,
                        ),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--clean", action="store_true")
    run(p.parse_args())
