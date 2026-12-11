"""Shared lens-model fitting. Validation observations are never accepted by this module's session API."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import BoardConfig
from .intrinsics import CalibrationObservation, filter_corner_outliers
from .joint import refine_stereo
from .lenses import check_lens, check_model, normalized_points, project_points, qualified_angle_deg
from .observations import Observation, usable
from .poses import board_pose
from .rectification import horizontal_rectification

WIDE_ANGLE_DEG = 55.0
WIDE_ANGLE_MIN_CORNERS = 6
QUADRANTS = ("upper-left", "upper-right", "lower-left", "lower-right")
ILL_CONDITIONED = re.compile(r"CALIB_CHECK_COND - Ill-conditioned matrix for input array (\d+)")


def wide_angle_counts(pixels, K, D, image_size, *, lens_model="fisheye"):
    """Detected corners beyond WIDE_ANGLE_DEG in each quadrant of one eye's original image."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    counts = dict.fromkeys(QUADRANTS, 0)
    if not len(pixels):
        return counts
    try:
        xy = normalized_points(pixels, K, D, lens_model=lens_model).reshape(-1, 2)
        wide = np.degrees(np.arctan(np.linalg.norm(xy, axis=1))) >= WIDE_ANGLE_DEG
    except ValueError:
        # Some corners lie beyond the model's range: count only those it can measure. A refit
        # that covers them recounts this view.
        wide = np.zeros(len(pixels), dtype=bool)
        for index, pixel in enumerate(pixels):
            try:
                xy = normalized_points(pixel, K, D, lens_model=lens_model).reshape(2)
            except ValueError:
                continue
            wide[index] = np.degrees(np.arctan(np.linalg.norm(xy))) >= WIDE_ANGLE_DEG
    width, height = image_size
    for key in QUADRANTS:
        vertical, horizontal = key.split("-")
        inside = ((pixels[:, 1] < height / 2) == (vertical == "upper")) & (
            (pixels[:, 0] < width / 2) == (horizontal == "left"))
        counts[key] = int(np.sum(wide & inside))
    return counts


def invertible(observation, model):
    """Whether ``model`` can undistort every corner of a stereo view in both eyes."""
    try:
        for eye, K, D in (("left", model.K1, model.D1), ("right", model.K2, model.D2)):
            normalized_points(getattr(observation, f"{eye}_points"), K, D,
                              lens_model=model.lens_model)
    except (ValueError, cv2.error):
        return False
    return True


def wide_angle_support(retained, model):
    """Training views per image corner with retained corners beyond WIDE_ANGLE_DEG.

    The edge failures investigated on 3 November 2026 came from sparsely constrained
    image corners. This is a coverage report only; it is never an acceptance criterion.
    """
    result = {"threshold_deg": WIDE_ANGLE_DEG, "minimum_corners": WIDE_ANGLE_MIN_CORNERS}
    for eye, views, K, D in (("left", retained[0], model.K1, model.D1),
                             ("right", retained[1], model.K2, model.D2)):
        counts = dict.fromkeys(QUADRANTS, 0)
        for view in views:
            try:
                found = wide_angle_counts(view.image_points, K, D, model.image_size,
                                          lens_model=model.lens_model)
            except ValueError:
                continue
            for key in counts:
                counts[key] += int(found[key] >= WIDE_ANGLE_MIN_CORNERS)
        result[eye] = counts
    return result


# A minimal multi-view seed, never an acceptance criterion. The guided workflow
# also requires pose diversity; fresh measurements decide whether a fit passes.
MIN_FIT_VIEWS = 3


@dataclass
class Calibration:
    image_size: tuple[int, int]
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    rms: tuple[float, float, float]
    lens_model: str = "fisheye"
    # Per-eye off-axis angle (deg) the training data qualified (fisheye); None: 90 deg.
    qualified_deg: tuple[float, float] | None = None

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data):
        model = cls(
            **{
                k: v
                if k == "lens_model" or v is None
                else tuple(v)
                if k in ("image_size", "rms", "qualified_deg")
                else np.asarray(v, dtype=np.float64)
                for k, v in data.items()
            }
        )
        model.check()
        return model

    def check(self):
        for key, shape in {
            "K1": (3, 3),
            "K2": (3, 3),
            "R": (3, 3),
            "R1": (3, 3),
            "R2": (3, 3),
            "P1": (3, 4),
            "P2": (3, 4),
            "Q": (4, 4),
        }.items():
            value = getattr(self, key)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid calibration matrix: {key}")
        qualified = self.qualified_deg or (None, None)
        if len(qualified) != 2:
            raise ValueError("Expected a qualified angle for each eye.")
        for (K, D), limit in zip(((self.K1, self.D1), (self.K2, self.D2)), qualified):
            check_lens(K, D, self.image_size, self.lens_model, limit)
        for R in (self.R, self.R1, self.R2):
            if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(
                np.linalg.det(R), 1, atol=1e-6
            ):
                raise ValueError("Calibration contains an improper rotation.")
        if (
            self.T.shape not in ((3,), (3, 1))
            or not np.all(np.isfinite(self.T))
            or np.linalg.norm(self.T) <= 0
        ):
            raise ValueError("Stereo baseline is not valid.")
        if (
            len(self.image_size) != 2
            or min(self.image_size) <= 0
            or len(self.rms) != 3
            or not np.all(np.isfinite(self.rms))
            or min(self.rms) < 0
        ):
            raise ValueError("Invalid calibration size or RMS.")


def fit(
    observations: list[Observation], board: BoardConfig, *, lens_model="fisheye", intrinsics=None,
    progress=None, _set_aside=(),
):
    check_model(lens_model)
    if len(observations) < MIN_FIT_VIEWS:
        raise ValueError("A numerical seed needs at least three distinct board poses.")
    size = observations[0].image_size
    objects = board.create().getChessboardCorners().astype(np.float64)
    for observation in observations:
        if observation.image_size != size:
            raise ValueError("Training images have different resolutions.")
        valid, reason = usable(observation, board)
        if not valid:
            raise ValueError(f"{observation.name}: {reason}")

    def fit_eyes(active):
        results, retained, removed = [], [], {}
        for eye in ("left", "right"):
            if progress:
                progress(f"{eye}_intrinsics")
            views = []
            for observation in active:
                ids = getattr(observation, f"{eye}_ids").copy()
                images = getattr(observation, f"{eye}_points").copy()
                views.append(
                    CalibrationObservation(
                        observation.name,
                        Path(observation.name),
                        objects[ids].reshape(-1, 1, 3),
                        images.reshape(-1, 1, 2),
                        ids,
                        len(ids),
                        0,
                        1.0,
                        "recorded",
                        0.0,
                    )
                )
            if intrinsics is None:
                result, exclusions = filter_corner_outliers(
                    views, size, 1.0, 12, 5, lens_model=lens_model
                )
            else:
                # Explicit independently fitted intrinsics: do not refit or filter with stereo checks.
                source = intrinsics[len(results)]
                # (K, D, rms[, qualified_deg]): a supplied model keeps its own fold domain.
                check_lens(source[0], source[1], size, lens_model,
                           source[3] if len(source) > 3 else None)
                squared_errors = []
                for view in views:
                    r, t = board_pose(
                        view.object_points,
                        view.image_points,
                        source[0],
                        source[1],
                        lens_model=lens_model,
                    )
                    predicted = project_points(
                        view.object_points, r, t, source[0], source[1], lens_model=lens_model
                    )[0].reshape(-1, 2)
                    squared_errors.extend(
                        np.sum((predicted - view.image_points.reshape(-1, 2)) ** 2, axis=1)
                    )
                measured_rms = float(np.sqrt(np.mean(squared_errors)))
                result, exclusions = (measured_rms, source[0], source[1]), []
            results.append(result)
            retained.append(views)
            removed[eye] = [asdict(x) for x in exclusions]
        return results, retained, removed

    # OpenCV's fisheye model represents directions in front of the camera only: a view whose
    # corners reach about 90 deg off-axis (the rim of a ~190 deg image circle) has an
    # ill-conditioned pose, and CALIB_CHECK_COND rejects the whole fit. Such a view is set
    # aside for this fit (both eyes, so stereo pairs stay aligned), named in the diagnostics,
    # and the fit is repeated; never more than a quarter of the views.
    active = [o for o in observations if o.name not in set(_set_aside)]
    set_aside = list(_set_aside)
    limit = max(1, len(observations) // 4)
    while True:
        try:
            results, retained, removed = fit_eyes(active)
            break
        except cv2.error as error:
            match = ILL_CONDITIONED.search(str(error))
            if (lens_model != "fisheye" or intrinsics is not None or match is None
                    or int(match.group(1)) >= len(active) or len(set_aside) >= limit
                    or len(active) - 1 < MIN_FIT_VIEWS):
                raise
            set_aside.append(active.pop(int(match.group(1))).name)
    # Keep all retained points from each eye. OpenCV 5 registerCameras accepts
    # different point sets in each view; object coordinates establish correspondence.
    stereo, excluded_pairs = [], []
    for left, right in zip(*retained):
        common = np.intersect1d(left.corner_ids, right.corner_ids)
        if (
            len(common) < 12
            or np.linalg.matrix_rank(objects[common, :2] - objects[common, :2].mean(axis=0)) < 2
        ):
            excluded_pairs.append(left.name)
            continue
        stereo.append((left, right))
    if len(stereo) < MIN_FIT_VIEWS:
        raise ValueError("Too few usable poses remain after training corner filtering.")
    K1, D1 = results[0][1:3]
    K2, D2 = results[1][1:3]

    def qualified(K1, D1, K2, D2):
        """Each eye's fold-free domain from its own retained training corners (fisheye)."""
        if lens_model != "fisheye":
            return None
        return tuple(
            qualified_angle_deg(K, D, np.vstack([v.image_points.reshape(-1, 2) for v in views]))
            for (K, D), views in zip(((K1, D1), (K2, D2)), retained))

    if progress:
        progress("stereo_extrinsics")
    camera_model = cv2.CALIB_MODEL_FISHEYE if lens_model == "fisheye" else cv2.CALIB_MODEL_PINHOLE
    arrays = [
        [
            np.ascontiguousarray(getattr(pair[eye], attr), dtype=np.float32).reshape(-1, 1, dim)
            for pair in stereo
        ]
        for attr, dim in (("object_points", 3), ("image_points", 2))
        for eye in (0, 1)
    ]
    rms, R, T, *_ = cv2.registerCameras(
        *arrays,
        K1.copy(),
        D1.copy(),
        camera_model,
        K2.copy(),
        D2.copy(),
        camera_model,
        np.eye(3),
        np.zeros((3, 1)),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7),
    )
    rms_values = (float(results[0][0]), float(results[1][0]), float(rms))
    solver = "opencv5_registerCameras_all_retained_points"
    joint = {"applied": False, "reason": "explicit intrinsics are kept fixed"}
    if intrinsics is None:
        # Shared board poses let each eye's corners constrain the other eye's lens model.
        try:
            refined, summary = refine_stereo(
                [((a.corner_ids, a.image_points), (b.corner_ids, b.image_points))
                 for a, b in stereo],
                objects, size, K1, D1, K2, D2, R, T, lens_model=lens_model,
                qualified_deg=qualified(K1, D1, K2, D2),
            )
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            joint = {"applied": False, "reason": str(error)}
        else:
            # An unconverged solve is kept only if it strictly improves the training objective.
            if summary["after_rms_px"] < summary["before_rms_px"] or (
                summary["converged"] and summary["after_rms_px"] <= summary["before_rms_px"]
            ):
                K1, D1, K2, D2, R, T = refined
                rms_values = (summary["after_left_rms_px"], summary["after_right_rms_px"],
                              summary["after_rms_px"])
                solver = "joint_stereo_bundle_adjustment_all_retained_points"
                joint = {"applied": True, **summary,
                         "initial_rms_px": [float(x) for x in
                                            (results[0][0], results[1][0], rms)]}
            else:
                joint = {"applied": False, "reason": "did not improve the training objective",
                         **summary}
    rectified = horizontal_rectification(K1, D1, K2, D2, size, R, T, lens_model=lens_model)
    model = Calibration(
        size,
        K1,
        D1,
        K2,
        D2,
        R,
        T,
        *rectified,
        rms_values,
        lens_model,
        qualified(K1, D1, K2, D2),
    )
    model.check()
    # A view the fitted model cannot undistort everywhere (a corner past 90 deg off-axis, or
    # past the polynomial's range) is not represented by it either: set it aside like an
    # ill-conditioned one and refit, so every used view can be assessed for stability.
    if lens_model == "fisheye" and intrinsics is None:
        beyond = [o.name for o in active if not invertible(o, model)]
        if beyond and len(set_aside) + len(beyond) <= limit and (
                len(active) - len(beyond) >= MIN_FIT_VIEWS):
            return fit(observations, board, lens_model=lens_model, progress=progress,
                       _set_aside=[*set_aside, *beyond])
    return model, {
        "removed_training_corners": removed,
        "excluded_stereo_pairs": excluded_pairs,
        # Training views OpenCV's fisheye fit could not condition (rim of the image circle).
        "ill_conditioned_views": set_aside,
        # Off-axis angles (deg, per eye) up to which the lens model is qualified by data.
        "qualified_deg": list(model.qualified_deg) if model.qualified_deg else None,
        "stereo_points_per_eye": [
            [len(left.corner_ids), len(right.corner_ids)] for left, right in stereo
        ],
        "stereo_solver": solver,
        "joint_refinement": joint,
        "wide_angle_support": wide_angle_support(retained, model),
        "lens_model": lens_model,
        # Views the fit used; supplied_pairs also counts those set aside.
        "training_pairs": len(active),
        "supplied_pairs": len(observations),
    }


def export(model: Calibration, directory: Path):
    model.check()
    directory.mkdir(parents=True, exist_ok=True)
    matrices = {k: v for k, v in asdict(model).items() if isinstance(v, np.ndarray)}
    np.savez(
        directory / "stereo_params.npz",
        **matrices,
        image_size=model.image_size,
        model=model.lens_model,
        rms=model.rms,
        length_unit="mm",
        translation_convention="X_right=R*X_left+T",
        **({"qualified_deg": np.asarray(model.qualified_deg)} if model.qualified_deg else {}),
    )
    storage = cv2.FileStorage(str(directory / "stereo_params.yaml"), cv2.FILE_STORAGE_WRITE)
    try:
        for key, value in matrices.items():
            storage.write(key, value)
        storage.write("model", model.lens_model)
        storage.write("distortion_model", model.lens_model)
        storage.write("image_width", model.image_size[0])
        storage.write("image_height", model.image_size[1])
        storage.write("length_unit", "mm")
        storage.write("translation_convention", "X_right=R*X_left+T")
        if model.qualified_deg:
            # Beyond these off-axis angles (deg) the lens model is unmeasured extrapolation.
            storage.write("qualified_deg_left", float(model.qualified_deg[0]))
            storage.write("qualified_deg_right", float(model.qualified_deg[1]))
    finally:
        storage.release()
    for index, (eye, K, D, rms) in enumerate((
        ("left", model.K1, model.D1, model.rms[0]),
        ("right", model.K2, model.D2, model.rms[1]),
    )):
        np.savez(
            directory / f"{eye}_{model.lens_model}.npz",
            rms=rms,
            mtx=K,
            dist=D,
            model=model.lens_model,
            image_size=model.image_size,
            **({"qualified_deg": float(model.qualified_deg[index])} if model.qualified_deg else {}),
        )
