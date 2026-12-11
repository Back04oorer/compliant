"""Historical viewport diagnostics; these do not qualify a calibration."""

from dataclasses import dataclass, field

import numpy as np

from .lenses import undistort_points


@dataclass(frozen=True)
class StereoParameters:
    image_size: tuple[int, int]
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    model: str = "pinhole"


@dataclass(frozen=True)
class BoardDetection:
    corners_by_id: dict[int, np.ndarray]
    charuco_by_id: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationMetrics:
    common_marker_count: int
    matched_point_count: int
    mean: float
    median: float
    p95: float
    maximum: float
    status: str


def calculate_validation_metrics(left, right, parameters, min_markers=6):
    markers = sorted(left.corners_by_id.keys() & right.corners_by_id.keys())
    ids = sorted(left.charuco_by_id.keys() & right.charuco_by_id.keys())
    if not markers and not ids:
        return ValidationMetrics(0, 0, *([float("nan")] * 4), "INSUFFICIENT")
    views = []
    for index, detection in enumerate((left, right), 1):
        points = (
            np.array([detection.charuco_by_id[i] for i in ids])
            if ids
            else np.concatenate([detection.corners_by_id[i] for i in markers])
        )
        views.append(
            undistort_points(
                points,
                getattr(parameters, f"K{index}"),
                getattr(parameters, f"D{index}"),
                R=getattr(parameters, f"R{index}"),
                P=getattr(parameters, f"P{index}"),
                lens_model=parameters.model,
            ).reshape(-1, 2)
        )
    errors = np.abs(views[0][:, 1] - views[1][:, 1])
    p95 = float(np.percentile(errors, 95))
    enough = len(ids) >= 12 if ids else len(markers) >= min_markers
    status = (
        "INSUFFICIENT" if not enough else "PASS" if p95 < 2 else "WARNING" if p95 <= 3 else "FAIL"
    )
    return ValidationMetrics(
        len(markers),
        len(errors),
        float(np.mean(errors)),
        float(np.median(errors)),
        p95,
        float(np.max(errors)),
        status,
    )
