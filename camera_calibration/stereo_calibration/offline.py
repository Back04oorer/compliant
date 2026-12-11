"""Image-folder workflows; all detection, geometry and solvers come from the shared core."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .artifacts import Intrinsics, load_intrinsic
from .calibration import ILL_CONDITIONED, MIN_FIT_VIEWS, export, fit
from .intrinsics import CalibrationObservation, filter_corner_outliers
from .lenses import check_lens, qualified_angle_deg
from .observations import Detector, Observation, usable


def images(directory):
    paths = sorted(
        p
        for p in Path(directory).expanduser().iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    if not paths:
        raise ValueError(f"No images in {directory}.")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Image stems must be unique for unambiguous stereo pairing.")
    return paths


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}.")
    return image


def fit_single(directory, output, board, model):
    detector = Detector(board)
    objects = board.create().getChessboardCorners()
    views, rejected, size = [], [], None
    for path in images(directory):
        image = read_image(path)
        current = tuple(reversed(image.shape[:2]))
        if size is not None and current != size:
            raise ValueError(f"Mixed image resolutions: {path}.")
        size = current
        ids, pixels, quality = detector.observe_eye(image, detector.detectors[0], full=True)
        if (
            len(ids) < 12
            or np.linalg.matrix_rank(objects[ids, :2] - objects[ids, :2].mean(axis=0)) < 2
        ):
            rejected.append({"name": path.name, "reason": "Need 12 non-collinear visible corners."})
            continue
        views.append(
            CalibrationObservation(
                path.name,
                path,
                objects[ids].reshape(-1, 1, 3),
                pixels.reshape(-1, 1, 2),
                ids,
                len(ids),
                quality["markers"],
                quality["detector_scale"],
                quality["detector_variant"],
                quality["sharpness"],
            )
        )
    if len(views) < MIN_FIT_VIEWS:
        raise ValueError(
            "Need at least three usable, distinct poses; collect more diverse views for accuracy."
        )
    # As in the stereo fit: a view at the rim of a wide fisheye image circle that OpenCV
    # cannot condition is set aside (named in the report), at most a quarter of the views.
    supplied, set_aside = len(views), []
    while True:
        attempt = copy.deepcopy(views)  # Corner filtering edits views; retry from the originals.
        try:
            result, removed = filter_corner_outliers(attempt, size, 1.0, 12, 5, lens_model=model)
            break
        except cv2.error as error:
            match = ILL_CONDITIONED.search(str(error))
            if (model != "fisheye" or match is None or int(match.group(1)) >= len(views)
                    or len(set_aside) >= max(1, supplied // 4) or len(views) - 1 < MIN_FIT_VIEWS):
                raise
            set_aside.append(views.pop(int(match.group(1))).name)
    views = attempt
    rms, K, D, *_ = result
    # Fold-free where the data qualifies the model (see qualified_angle_deg).
    qualified = (qualified_angle_deg(K, D, np.vstack([v.image_points.reshape(-1, 2) for v in views]))
                 if model == "fisheye" else None)
    check_lens(K, D, size, model, qualified)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    Intrinsics(K, D, size, model, float(rms), qualified).save(output / f"intrinsics_{model}.npz")
    report = {
        "lens_model": model,
        "board": board.to_dict(),
        "image_size": size,
        "fit_rms_px": float(rms),
        "training_views": len(views),
        "ill_conditioned_views": set_aside,
        "qualified_deg": qualified,
        "rejected_views": rejected,
        "removed_training_corners": [asdict(value) for value in removed],
        "physical_accuracy_verified": False,
        "scope": "Intrinsic fit only; training RMS is not independent validation.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def fit_pairs(left_dir, right_dir, output, board, model, *, left_params=None, right_params=None):
    left, right = ({p.stem: p for p in images(folder)} for folder in (left_dir, right_dir))
    if left.keys() != right.keys():
        raise ValueError(
            "Left/right folders must have the same image stems; no silent unmatched pairing."
        )
    detector = Detector(board)
    observations, rejected = [], []
    for stem in sorted(left):
        a, b = read_image(left[stem]), read_image(right[stem])
        if a.shape != b.shape:
            raise ValueError(f"Left/right image sizes differ for {stem}.")
        values = [
            detector.observe_eye(view, detect, full=True)
            for view, detect in zip((a, b), detector.detectors)
        ]
        observation = Observation(
            stem,
            tuple(reversed(a.shape[:2])),
            *[v for ids, pixels, _ in values for v in (ids, pixels)],
        )
        valid, reason = usable(observation, board)
        if valid:
            observations.append(observation)
        else:
            rejected.append({"name": stem, "reason": reason})
    supplied = None
    if bool(left_params) != bool(right_params):
        raise ValueError("Supply both left and right intrinsic files, or neither.")
    if left_params and observations:
        supplied = [
            load_intrinsic(path, expected_size=observations[0].image_size, lens_model=model)
            for path in (left_params, right_params)
        ]
        supplied = [(v.K, v.D, v.rms, v.qualified_deg) for v in supplied]
    calibration, report = fit(observations, board, lens_model=model, intrinsics=supplied)
    output = Path(output)
    export(calibration, output)
    report.update(
        board=board.to_dict(),
        calibration=calibration.to_dict(),
        rejected_views=rejected,
        physical_accuracy_verified=False,
        scope="Training fit only. Use separate fresh observations to validate.",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
