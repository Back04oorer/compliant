"""Stereo geometry diagnostics in millimetres; never a claim of absolute accuracy."""

import cv2
import numpy as np
from pydantic import BaseModel, Field, StrictInt

from .lenses import normalized_points
from .observations import usable
from .validation import coverage


class ReferenceMeasurement(BaseModel):
    """An independently measured length between two visible ChArUco corners."""

    capture_id: str
    corner_ids: tuple[StrictInt, StrictInt]
    length_mm: float = Field(gt=0, allow_inf_nan=False)
    uncertainty_mm: float = Field(gt=0, allow_inf_nan=False)
    source: str = Field(min_length=1)


def triangulate(observation, model, board):
    valid, reason = usable(observation, board)
    if not valid or observation.image_size != model.image_size:
        raise ValueError(reason if not valid else "Image size differs from the calibration.")
    ids, left, right = observation.common()
    a = normalized_points(left, model.K1, model.D1, lens_model=model.lens_model)
    b = normalized_points(right, model.K2, model.D2, lens_model=model.lens_model)
    homogeneous = cv2.triangulatePoints(
        np.column_stack([np.eye(3), np.zeros(3)]),
        np.column_stack([model.R, model.T.reshape(3)]),
        a.reshape(-1, 2).T,
        b.reshape(-1, 2).T,
    )
    if np.any(np.abs(homogeneous[3]) < 1e-12):
        raise ValueError("Triangulated corner is at infinity.")
    xyz = (homogeneous[:3] / homogeneous[3]).T
    if (
        not np.isfinite(xyz).all()
        or np.any(xyz[:, 2] <= 0)
        or np.any((xyz @ model.R.T + model.T.reshape(3))[:, 2] <= 0)
    ):
        raise ValueError("Triangulated corners are not in front of both cameras.")
    return ids, xyz


# A reconstructed corner is flagged when it lies this far from the best-fitting rigid
# board (and three times the view's median distance): typically a poorly localized corner.
OUTLIER_CORNER_MM = 2.0


def board_fit(xyz, objects, weights=None):
    """Similarity fit of nominal board corners to reconstructed ones: scale, residuals (mm).

    ``weights`` (0/1) selects the corners that determine the fit; residuals are returned
    for every corner.
    """
    w = np.ones(len(xyz)) if weights is None else np.asarray(weights, dtype=float)
    mean_obj = np.average(objects, axis=0, weights=w)
    mean_xyz = np.average(xyz, axis=0, weights=w)
    centred_obj, centred_xyz = objects - mean_obj, xyz - mean_xyz
    u, s, vt = np.linalg.svd((centred_xyz * w[:, None]).T @ centred_obj)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    scale = float(np.sum(s * np.diag(sign)) / np.sum(w[:, None] * centred_obj**2))
    residual = np.linalg.norm(centred_xyz - scale * centred_obj @ rotation.T, axis=1)
    return scale, residual


def robust_board_fit(xyz, objects):
    """Fit, set aside corners far off the board shape, refit on the rest, and flag."""
    _, residual = board_fit(xyz, objects)
    inliers = residual <= max(OUTLIER_CORNER_MM, 3 * float(np.median(residual)))
    if inliers.sum() >= 4:
        scale, residual = board_fit(xyz, objects, inliers)
    else:
        scale, residual = board_fit(xyz, objects)
    limit = max(OUTLIER_CORNER_MM, 3 * float(np.median(residual)))
    return scale, residual, residual > limit


def physical_report(observations, model, board, references=()):
    """Keep failed views. Report only measured corner locations, including under occlusion."""
    objects = board.create().getChessboardCorners().astype(float)
    views, reconstructed, lengths = [], {}, {}
    for observation in observations:
        try:
            ids, xyz = triangulate(observation, model, board)
            reconstructed[observation.name] = dict(zip(ids.tolist(), xyz))
            centered = xyz - xyz.mean(axis=0)
            normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
            distances = centered @ normal
            # All pairs, rather than only edges visible on an unoccluded board.
            i, j = np.triu_indices(len(ids), k=1)
            measured = np.linalg.norm(xyz[i] - xyz[j], axis=1)
            errors = measured - np.linalg.norm(objects[ids[i]] - objects[ids[j]], axis=1)
            for a, b, distance in zip(ids[i].tolist(), ids[j].tolist(), measured.tolist()):
                lengths.setdefault(tuple(sorted((a, b))), []).append(distance)
            scale, residual, outlier = robust_board_fit(xyz, objects[ids])
            views.append(
                {
                    "name": observation.name,
                    "corners": len(ids),
                    "plane_rms_mm": float(np.sqrt(np.mean(distances**2))),
                    "length_rms_mm": float(np.sqrt(np.mean(np.square(errors)))),
                    "length_bias_mm": float(np.mean(errors)),
                    # Robust to a few poorly localized corners, unlike the RMS above.
                    "length_median_abs_mm": float(np.median(np.abs(errors))),
                    "scale_error_percent": 100 * (scale - 1),
                    "outlier_corners": [
                        {"id": int(i), "offset_mm": float(r)}
                        for i, r, flagged in zip(ids, residual, outlier) if flagged
                    ],
                    "depth_range_mm": [float(xyz[:, 2].min()), float(xyz[:, 2].max())],
                }
            )
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            views.append({"name": observation.name, "error": str(error)})
    comparisons = []
    for value in references:
        reference = ReferenceMeasurement.model_validate(value)
        if reference.corner_ids[0] == reference.corner_ids[1]:
            raise ValueError("A reference must name two different corners.")
        available = reconstructed.get(reference.capture_id, {})
        if any(i not in available for i in reference.corner_ids):
            raise ValueError(f"Reference corners were not reconstructed in {reference.capture_id}.")
        a, b = (available[i] for i in reference.corner_ids)
        measured = float(np.linalg.norm(a - b))
        error = measured - reference.length_mm
        comparisons.append(
            {
                **reference.model_dump(),
                "reconstructed_mm": measured,
                "error_mm": error,
                "within_reference_uncertainty": abs(error) <= reference.uncertainty_mm,
            }
        )
    repeatability = [
        float(np.std(values, ddof=1)) for values in lengths.values() if len(values) > 1
    ]
    return {
        "length_unit": "mm",
        "physical_accuracy_verified": False,
        "scope": "Board consistency and repeated length measurements, not absolute depth accuracy. "
        "Board-derived scale checks are not independent of the scale used for fitting. "
        "Reference uncertainty excludes camera reconstruction uncertainty.",
        "views": views,
        "independent_references": comparisons,
        "repeated_length_std_median_mm": float(np.median(repeatability)) if repeatability else None,
        "coverage": {eye: coverage(observations, eye) for eye in ("left", "right")},
        "coverage_scope": "Observed corners only. Occluded or unsampled locations remain unverified.",
    }


# Board-size consistency between training and the current checks. The same rigid board
# must reconstruct at the same size; a difference means the board or the camera changed
# after training (e.g. the 3 November session: about -1% in later captures). Pixel checks
# cannot detect it, so it is reported as a warning, never as a pass/fail criterion.
SIZE_DRIFT_LIMIT_PERCENT = 0.5
SIZE_DRIFT_MIN_CHECKS = 5


def view_size(observation, model, board, objects):
    """Reconstructed board size error (%) and median depth (m) of one view, or None."""
    try:
        ids, xyz = triangulate(observation, model, board)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return None
    scale, _, _ = robust_board_fit(xyz, objects[ids])
    return 100 * (scale - 1), float(np.median(xyz[:, 2])) / 1000


def size_consistency(training, checks, model, board):
    """Compare current checks with the training views' size at the same distance."""
    objects = board.create().getChessboardCorners().astype(float)
    train = np.array([v for v in (view_size(o, model, board, objects) for o in training) if v])
    check = np.array([v for v in (view_size(o, model, board, objects) for o in checks) if v])
    result = {"limit_percent": SIZE_DRIFT_LIMIT_PERCENT, "checks": len(check),
              "training_views": len(train), "warning": False}
    if len(train) < 3 or len(check) < SIZE_DRIFT_MIN_CHECKS:
        result["message"] = "Not enough views yet to compare board size."
        return result
    # Size can drift slightly with distance; compare each check with the training trend.
    depth = train[:, 1]
    design = np.column_stack([np.ones(len(train)), depth])
    coef = (np.linalg.lstsq(design, train[:, 0], rcond=None)[0]
            if len(train) >= 10 and np.ptp(depth) > 0.05 else [np.median(train[:, 0]), 0.0])
    residual = train[:, 0] - (coef[0] + coef[1] * depth)
    spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    offset = check[:, 0] - (coef[0] + coef[1] * check[:, 1])
    difference = float(np.median(offset))
    result.update(
        training_size_percent=float(np.median(train[:, 0])),
        checks_size_percent=float(np.median(check[:, 0])),
        difference_percent=difference,
        standard_error_percent=1.2533 * spread / np.sqrt(len(check)),
        warning=abs(difference) > SIZE_DRIFT_LIMIT_PERCENT,
    )
    result["message"] = (
        f"The board measures {abs(difference):.1f}% {'smaller' if difference < 0 else 'larger'} "
        "in the checks than in training at the same distance. The board or the camera changed "
        "after training (a different or remounted print, bent board, or camera knock). Pixel "
        "checks cannot see this; millimetre measurements will carry this error. Use one rigid "
        "board and train and check in one sitting."
        if result["warning"] else
        f"Board size in the checks matches training ({difference:+.2f}% at the same distance).")
    return result


# Work surface (stereo). The resting surface views define the plane where measurements are
# made. A surface check must lie on that plane; it then reports the board's size there.
SURFACE_OFFSET_FRACTION = 0.03  # Of the surface distance (a 66 cm surface: 20 mm).
SURFACE_OFFSET_MIN_MM = 15.0
# On the 4 November rig (160° fisheye, 6 cm baseline, table at 66 cm) about +0.55% remained
# after surface training; 3 to 8 resting views changed it by <0.1% and dropping close views
# did not help. Above 1% points to a real problem rather than this lens-model limit.
SURFACE_SIZE_LIMIT_PERCENT = 1.0
# Operator-interface heuristic: below this many pixels per square, marker bits get small
# for reliable detection (AprilTag 25h9 markers are 7 cells across 30/38 of a square).
SURFACE_MIN_SQUARE_PX = 20.0


def _plane(clouds):
    xyz = np.vstack(clouds)
    point = xyz.mean(axis=0)
    normal = np.linalg.svd(xyz - point, full_matrices=False)[2][-1]
    return point, (-normal if normal @ point > 0 else normal)


def surface_plane(observations, model, board):
    """Fit the work-surface plane to the triangulated corners of the resting placements.

    A placement whose median corner lies off the plane by more than the surface tolerance
    (lifted, or not on this surface) is excluded and listed; the plane is refitted without
    it. The normal points toward the cameras. ``distance_mm`` is the perpendicular distance
    from the left camera; ``tilt_deg`` is the angle between its optical axis and the normal.
    """
    clouds, names = [], []
    for observation in observations:
        try:
            clouds.append(triangulate(observation, model, board)[1])
            names.append(observation.name)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
    if not clouds:
        return None
    excluded = {}  # Index -> offset (mm).
    while len(clouds) - len(excluded) >= 2:
        point, normal = _plane([c for i, c in enumerate(clouds) if i not in excluded])
        distance = float(-normal @ point)
        offsets = {i: float(np.median((c - point) @ normal)) for i, c in enumerate(clouds)
                   if i not in excluded}
        index, worst = max(offsets.items(), key=lambda item: abs(item[1]))
        if abs(worst) <= max(SURFACE_OFFSET_MIN_MM, SURFACE_OFFSET_FRACTION * distance):
            break
        excluded[index] = worst
    kept = [c for i, c in enumerate(clouds) if i not in excluded]
    point, normal = _plane(kept)
    # Report each excluded placement against the final plane, not one it biased.
    excluded = {i: float(np.median((clouds[i] - point) @ normal)) for i in excluded}
    xyz = np.vstack(kept)
    offsets = (xyz - point) @ normal
    return {
        "point_mm": point.tolist(),
        "normal": normal.tolist(),
        "distance_mm": float(-normal @ point),
        "centre_distance_mm": float(np.median([np.linalg.norm(c.mean(axis=0)) for c in kept])),
        "tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))),
        "flatness_rms_mm": float(np.sqrt(np.mean(offsets ** 2))),
        "views": len(kept),
        # Off the surface by this much (mm, + toward the cameras): not used for the plane.
        "excluded_views": {names[i]: round(offset, 1) for i, offset in excluded.items()},
    }


def plane_offset(observation, model, board, plane):
    """Median signed distance (mm) of a view's corners from the plane; positive is above it."""
    _, xyz = triangulate(observation, model, board)
    return float(np.median((xyz - np.asarray(plane["point_mm"])) @ np.asarray(plane["normal"])))


def surface_tolerance_mm(plane):
    return max(SURFACE_OFFSET_MIN_MM, SURFACE_OFFSET_FRACTION * plane["distance_mm"])


def work_surface(plane, views, square_px, board, centres=(), ended=None):
    """Summarize accuracy at the work surface from its checks' millimetre diagnostics.

    ``views`` are the active surface-check validation views (with ``physical``);
    ``square_px`` lists the board's square size in pixels in every surface image;
    ``centres`` are the resting placements' normalized left-image board centres, and
    ``ended`` the placement count at which the operator said the surface had no more room.
    """
    if plane is None:
        return None
    checks = []
    for view in views:
        physical = view.get("physical") or {}
        checks.append({
            "region": view.get("region"), "passed": view.get("passed"),
            "surface_offset_mm": view.get("surface_offset_mm"),
            "size_error_percent": physical.get("scale_error_percent"),
            "length_median_abs_mm": physical.get("length_median_abs_mm"),
        })
    sizes = [c["size_error_percent"] for c in checks if c["size_error_percent"] is not None]
    smallest = min(square_px) if square_px else None
    # The area between the placements' centres, as a share of the image: what was measured,
    # not a claim about the rest of the surface.
    points = np.asarray(centres, dtype=np.float32).reshape(-1, 2)
    coverage = (float(cv2.contourArea(cv2.convexHull(points))) * 100 if len(points) >= 3
                else 0.0)
    result = dict(plane, checks=checks, size_limit_percent=SURFACE_SIZE_LIMIT_PERCENT,
                  smallest_square_px=smallest, warning=bool(sizes) and max(map(abs, sizes)) > SURFACE_SIZE_LIMIT_PERCENT,
                  placement_coverage_percent=coverage, ended_after=ended)
    distance = f"The work surface is {plane['distance_mm'] / 10:.1f} cm from the left camera"
    distance += f" (tilted {plane['tilt_deg']:.0f}° from its axis)."
    if len(points) >= 3:
        distance += (f" The resting placements' centres span {coverage:.0f}% of the view; "
                     "accuracy elsewhere on the surface was not measured.")
    if ended is not None:
        distance += (f" The table step was ended after {ended} placements: no room for more "
                     "on this surface.")
    if not sizes:
        accuracy = "Surface checks are still to come."
    else:
        worst = max(sizes, key=abs)
        accuracy = (f"On the surface the board measures {worst:+.2f}% at worst "
                    f"(≈{abs(worst) / 100 * plane['distance_mm']:.1f} mm of depth). ")
        accuracy += ("That is above ±1%: check the board lies flat and its measured square size "
                     "is entered, and that the resting views covered the whole work area."
                     if result["warning"] else "Within the ±1% guide.")
    if smallest is None:
        board_advice = ""
    elif smallest >= SURFACE_MIN_SQUARE_PX:
        board_advice = f" Squares are at least {smallest:.0f} px there, enough for reliable detection."
    else:
        needed = board.square_mm * SURFACE_MIN_SQUARE_PX / smallest
        board_advice = (f" Squares are only {smallest:.0f} px there; for reliable detection use a "
                        f"board with squares of at least {needed:.0f} mm.")
    excluded = plane.get("excluded_views") or {}
    off = (f" {len(excluded)} placement{'s were' if len(excluded) > 1 else ' was'} not resting on "
           "the surface (" + ", ".join(f"{v:+.0f} mm" for v in excluded.values())
           + ") and did not define it." if excluded else "")
    result["message"] = f"{distance}{off} {accuracy}{board_advice}"
    return result
