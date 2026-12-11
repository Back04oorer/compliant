"""Small camera viewer using the same artifacts and lens operations as the dashboard."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .artifacts import load_intrinsic, load_stereo
from .config import LENS_MODELS
from .lenses import rectify_maps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, help="Explicit model-tagged NPZ calibration")
    parser.add_argument(
        "--model", choices=LENS_MODELS, help="Required only for untagged legacy files"
    )
    parser.add_argument("--mono", action="store_true", help="Single-camera intrinsic preview")
    parser.add_argument("--camera", default="0")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--mode", choices=("undistort", "rectify"), default="rectify")
    parser.add_argument("--output", default="undistorted_captures")
    args = parser.parse_args(argv)
    value = (load_intrinsic if args.mono else load_stereo)(args.params, lens_model=args.model)
    size = value.image_size
    model = value.lens_model
    width = size[0] if args.mono else size[0] * 2
    device = int(args.camera) if args.camera.isdigit() else args.camera
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    maps = {}

    def corrected(frame, mode):
        if (frame.shape[1], frame.shape[0]) != (width, size[1]):
            raise ValueError(
                "Camera resolution differs from calibration; refusing to rescale parameters."
            )
        views = [frame] if args.mono else [frame[:, : size[0]], frame[:, size[0] :]]
        if args.swap:
            views.reverse()
        if mode not in maps:
            inputs = (
                [(value.K, value.D, np.eye(3), value.K)]
                if args.mono
                else [
                    (
                        getattr(value, f"K{i}"),
                        getattr(value, f"D{i}"),
                        getattr(value, f"R{i}") if mode == "rectify" else np.eye(3),
                        getattr(value, f"P{i}") if mode == "rectify" else getattr(value, f"K{i}"),
                    )
                    for i in (1, 2)
                ]
            )
            maps[mode] = [rectify_maps(K, D, R, P, size, lens_model=model) for K, D, R, P in inputs]
        return np.hstack(
            [
                cv2.remap(view, *mapping, cv2.INTER_LINEAR)
                for view, mapping in zip(views, maps[mode])
            ]
        )

    try:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        if not camera.isOpened():
            raise ValueError(f"Cannot open camera {device}.")
        print(f"{model}: {size} per eye. m: change view, s: save corrected PNG, q: quit.")
        print("Preview only. Use the dashboard for fresh geometric verification.")
        mode = args.mode
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Camera read failed.")
            image = corrected(frame, mode)
            scale = min(1.0, 1600 / image.shape[1])
            preview = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
            cv2.imshow("Calibrated camera", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("m"):
                mode = "undistort" if mode == "rectify" else "rectify"
            if key == ord("s"):
                from datetime import datetime

                directory = Path(args.output)
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}.png"
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not write {path}.")
                print(path)
            if cv2.getWindowProperty("Calibrated camera", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
