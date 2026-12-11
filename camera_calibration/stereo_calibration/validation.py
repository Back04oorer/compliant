"""Evaluate frozen calibrations on complete, fresh observations."""

import cv2
import numpy as np

from .calibration import Calibration
from .lenses import normalized_points, project_points, undistort_points
from .observations import Observation, usable
from .opencv import points
from .poses import board_pose
from .rectification import horizontal_rectification

# Pixel-error budgets, shared by training diagnostics and independent checks.
RMS_TARGET_PX = 1.0
VERTICAL_MEDIAN_TARGET_PX = 0.5
VERTICAL_P95_TARGET_PX = 2.0
# Where the vertical epipolar error is measured. "equal_angle" uses elevation angles about
# the baseline (an equal-angle, LATLON-style rectification) at the central rectified pixel
# scale: identical to perspective rectification at the image centre, but without its
# sec^2 magnification toward wide field angles. Older candidates keep "perspective_rectified".
ACCEPTANCE_METRICS = ("equal_angle", "perspective_rectified")
METRIC_LABELS = {"equal_angle": "Full-field equal-angle epipolar",
                 "perspective_rectified": "Full-field rectified"}


def coverage(observations, eye):
    counts = np.zeros((3, 3), dtype=int)
    for observation in observations:
        pixels = getattr(observation, f"{eye}_points")
        for x, y in np.clip((pixels / observation.image_size * 3).astype(int), 0, 2):
            counts[y, x] += 1
    return counts.tolist()


def rectified_errors(observation: Observation, model: Calibration, *, with_visibility=False):
    if observation.image_size != model.image_size:
        raise ValueError("Observation resolution does not match the frozen calibration.")
    ids, left, right = observation.common()
    # Use the canonical projection, never a preview's crop or zoom setting.
    R1, R2, P1, P2, _ = horizontal_rectification(
        model.K1, model.D1, model.K2, model.D2, model.image_size,
        model.R, model.T, lens_model=model.lens_model,
    )
    a = undistort_points(
        points(left, 2), model.K1, model.D1, R=R1, P=P1, lens_model=model.lens_model
    ).reshape(-1, 2)
    b = undistort_points(
        points(right, 2), model.K2, model.D2, R=R2, P=P2, lens_model=model.lens_model
    ).reshape(-1, 2)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Rectification produced non-finite points; this view cannot pass.")
    result = (ids, a[:, 1] - b[:, 1])
    inside = np.all((a >= 0) & (a < model.image_size) & (b >= 0) & (b < model.image_size), axis=1)
    return (*result, inside) if with_visibility else result


def epipolar_angles(observation: Observation, model: Calibration):
    """Signed vertical ray-angle disagreement about the baseline, in central-pixel units.

    Unlike perspective-rectified pixels, this does not grow as sec^2 toward wide field
    angles. Diagnostic only; it never replaces or relaxes the rectified acceptance check.
    """
    _, left, right = observation.common()
    return epipolar_angle_points(left, right, model)


def epipolar_angle_points(left, right, model):
    """``epipolar_angles`` for already-paired left/right original pixels (any number of views)."""
    R1, R2, P1, *_ = horizontal_rectification(
        model.K1, model.D1, model.K2, model.D2, model.image_size,
        model.R, model.T, lens_model=model.lens_model,
    )
    elevations = []
    for pixels, K, D, rotation in ((left, model.K1, model.D1, R1), (right, model.K2, model.D2, R2)):
        xy = normalized_points(points(pixels, 2), K, D, lens_model=model.lens_model).reshape(-1, 2)
        rays = np.column_stack([xy, np.ones(len(xy))]) @ np.asarray(rotation).T
        elevations.append(np.arctan2(rays[:, 1], rays[:, 2]))
    return (elevations[0] - elevations[1]) * float(P1[0, 0])


def view_metrics(observation, model, board, *, acceptance="equal_angle"):
    if acceptance not in ACCEPTANCE_METRICS:
        raise ValueError(f"Unknown acceptance metric: {acceptance}")
    valid, reason = usable(observation, board)
    if not valid:
        raise ValueError(reason)
    ids, errors, inside = rectified_errors(observation, model, with_visibility=True)
    if len(ids) < 12:
        raise ValueError("Fewer than 12 common validation corners.")
    absolute = np.abs(errors)
    angular = epipolar_angles(observation, model)
    chosen = np.abs(angular) if acceptance == "equal_angle" else absolute
    result = {
        "name": observation.name,
        "corners": len(ids),
        "acceptance_metric": acceptance,
        "median_px": float(np.median(chosen)),
        "p95_px": float(np.percentile(chosen, 95)),
        "maximum_px": float(chosen.max()),
        "mean_px": float(chosen.mean()),
    }
    result["rectified"] = {
        "all": {"count": len(ids), "median_px": float(np.median(absolute)),
                "p95_px": float(np.percentile(absolute, 95))},
        "in_view": {
            "count": int(inside.sum()),
            "median_px": float(np.median(absolute[inside])) if inside.any() else None,
            "p95_px": float(np.percentile(absolute[inside], 95)) if inside.any() else None,
        },
    }
    result["rectified"]["angular"] = {
        "count": len(angular),
        "median_px": float(np.median(np.abs(angular))),
        "p95_px": float(np.percentile(np.abs(angular), 95)),
        "signed_median_px": float(np.median(angular)),
        "scope": "Elevation-angle disagreement about the baseline times the central rectified "
                 "focal length (equal-angle rectification). "
                 + ("Acceptance metric." if acceptance == "equal_angle" else
                    "Diagnostic for this candidate; it was accepted with perspective pixels."),
    }
    result["vertical_diagnostic_passed"] = (
        result["median_px"] < VERTICAL_MEDIAN_TARGET_PX
        and result["p95_px"] < VERTICAL_P95_TARGET_PX
    )
    failures, poses, issues = [], {}, []
    objects = board.create().getChessboardCorners().astype(np.float64)
    for eye, K, D in (("left", model.K1, model.D1), ("right", model.K2, model.D2)):
        eye_ids = getattr(observation, f"{eye}_ids")
        images = getattr(observation, f"{eye}_points")
        obj = objects[eye_ids]
        r, t = board_pose(obj, images, K, D, lens_model=model.lens_model)
        poses[eye] = (cv2.Rodrigues(r)[0], t)
        projected = project_points(obj, r, t, K, D, lens_model=model.lens_model)[0].reshape(-1, 2)
        residual = projected - images
        if not np.all(np.isfinite(residual)):
            raise ValueError(f"{eye.title()} reprojection produced non-finite residuals.")
        result[f"{eye}_reprojection_rms_px"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if result[f"{eye}_reprojection_rms_px"] >= RMS_TARGET_PX:
            failures.append(f"{eye.title()} reprojection RMS: {result[f'{eye}_reprojection_rms_px']:.3f} px; target < 1 px")
            issues.append({"metric": f"{eye}_reprojection_rms_px", "kind": "geometry",
                           "value": result[f"{eye}_reprojection_rms_px"], "limit": RMS_TARGET_PX})
        result[f"{eye}_residuals"] = np.column_stack([images, residual]).tolist()
    _, left, right = observation.common()
    for direction, source, transform, translation, K, D, measured in (
        ("left_to_right", "left", model.R, model.T, model.K2, model.D2, right),
        ("right_to_left", "right", model.R.T, -model.R.T @ model.T, model.K1, model.D1, left),
    ):
        rotation, position = poses[source]
        r = cv2.Rodrigues(transform @ rotation)[0]
        t = transform @ position + translation.reshape(3, 1)
        camera_points = objects[ids] @ cv2.Rodrigues(r)[0].T + t.reshape(3)
        if np.any(camera_points[:, 2] <= 0):
            raise ValueError(f"{direction} predicts a board behind the camera.")
        predicted = project_points(objects[ids], r, t, K, D, lens_model=model.lens_model)[0].reshape(-1, 2)
        residual = predicted - measured
        if not np.all(np.isfinite(residual)):
            raise ValueError(f"{direction} projection produced non-finite residuals.")
        result[f"{direction}_rms_px"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        result[f"{direction}_residuals"] = np.column_stack([measured, residual]).tolist()
        if result[f"{direction}_rms_px"] >= RMS_TARGET_PX:
            failures.append(f"Stereo {direction.replace('_', ' ')} RMS: {result[f'{direction}_rms_px']:.3f} px; target < 1 px")
            issues.append({"metric": f"{direction}_rms_px", "kind": "geometry",
                           "value": result[f"{direction}_rms_px"], "limit": RMS_TARGET_PX})
    _, left, _ = observation.common()
    result["vertical_errors"] = np.column_stack([left, errors]).tolist()
    result["geometry_passed"] = not failures
    for metric, label, limit in (
        ("median_px", "median", VERTICAL_MEDIAN_TARGET_PX),
        ("p95_px", "P95", VERTICAL_P95_TARGET_PX),
    ):
        if result[metric] >= limit:
            failures.append(f"{METRIC_LABELS[acceptance]} {label}: {result[metric]:.3f} px; "
                            f"target < {limit:g} px")
            issues.append({"metric": metric, "kind": "rectification", "value": result[metric], "limit": limit})
    result["issues"] = issues
    result["failed_checks"] = failures
    result["passed"] = not failures
    return result


def evaluate(observations, model, board, *, goals_complete=False, acceptance="equal_angle"):
    views = []
    for observation in observations:
        try:
            views.append(view_metrics(observation, model, board, acceptance=acceptance))
        except (ValueError, cv2.error) as error:
            # A failed held-out view remains in the denominator and in the report.
            views.append({"name": observation.name, "passed": False, "error": str(error),
                          "failed_checks": [str(error)],
                          "issues": [{"kind": "measurement", "message": str(error)}]})
    fit_ok = max(model.rms) < RMS_TARGET_PX
    passed = bool(goals_complete and views and fit_ok and all(v["passed"] for v in views))
    return {
        "passed": passed,
        "scope": "Geometric consistency; physical depth accuracy not measured.",
        "physical_accuracy_verified": False,
        "lens_model": model.lens_model,
        "fit_rms_px": list(model.rms),
        "fit_passed": fit_ok,
        "baseline_mm": float(np.linalg.norm(model.T)),
        "validation_views": views,
        "goals_complete": goals_complete,
        "coverage_scope": "Observed corners only; support rods and other unseen areas are not verified.",
        "coverage": {eye: coverage(observations, eye) for eye in ("left", "right")},
        "thresholds": {
            "fit_rms_px": RMS_TARGET_PX,
            "fresh_reprojection_rms_px": RMS_TARGET_PX,
            "fresh_inter_camera_rms_px": RMS_TARGET_PX,
        },
        "vertical_diagnostic_thresholds": {
            "median_px": VERTICAL_MEDIAN_TARGET_PX,
            "p95_px": VERTICAL_P95_TARGET_PX,
        },
        "acceptance_metric": acceptance,
        "projection": (
            "Acceptance: original full-resolution camera pixels; mono and bidirectional "
            "inter-camera reprojection, plus full-field vertical epipolar errors "
            + ("as elevation angles about the baseline at the central rectified pixel scale "
               "(equal-angle rectification)" if acceptance == "equal_angle"
               else "in the canonical perspective rectification")
            + ". No viewport cropping or held-out corner filtering."
        ),
    }
