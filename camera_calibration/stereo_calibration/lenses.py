"""Model-specific OpenCV operations, always in original sensor pixel coordinates.

The rational model is the explicit eight-coefficient pinhole extension. A four-
coefficient vector alone never identifies a fisheye model in an external file.
"""

import cv2
import numpy as np

from .config import LENS_MODELS
from .opencv import fit_intrinsics as fit_fisheye
from .opencv import points


def check_model(name):
    if name not in LENS_MODELS:
        raise ValueError(f"Unknown lens model: {name}")
    return name


def project_points(objects, rvec, tvec, K, D, *, lens_model="fisheye"):
    check_model(lens_model)
    function = cv2.fisheye.projectPoints if lens_model == "fisheye" else cv2.projectPoints
    return function(
        points(objects, 3), np.asarray(rvec, dtype=float), np.asarray(tvec, dtype=float), K, D
    )


def normalized_points(pixels, K, D, *, lens_model="fisheye"):
    check_model(lens_model)
    pixels = points(pixels, 2)
    if not pixels.size:
        return pixels.copy()
    if lens_model == "fisheye":
        result = cv2.fisheye.undistortPoints(pixels, K, D)
    else:
        result = cv2.undistortPoints(
            pixels,
            K,
            D,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-10),
        )
    if not np.isfinite(result).all() or np.any(np.all(result.reshape(-1, 2) == -1e6, axis=1)):
        raise ValueError("Some corners could not be undistorted.")
    rays = np.column_stack([result.reshape(-1, 2), np.ones(result.size // 2)])
    restored = project_points(rays, np.zeros(3), np.zeros(3), K, D, lens_model=lens_model)[
        0
    ].reshape(-1, 2)
    if (
        not np.isfinite(restored).all()
        or np.max(np.linalg.norm(restored - pixels.reshape(-1, 2), axis=1)) > 0.01
    ):
        raise ValueError("Undistortion did not converge in this image region.")
    return result


def undistort_points(pixels, K, D, *, R=None, P=None, lens_model="fisheye"):
    xy = normalized_points(pixels, K, D, lens_model=lens_model)
    if not xy.size or (R is None and P is None):
        return xy
    rays = np.column_stack([xy.reshape(-1, 2), np.ones(xy.size // 2)])
    if R is not None:
        rays = rays @ np.asarray(R).T
    if P is not None:
        rays = rays @ np.asarray(P)[:, :3].T
    if np.any(np.abs(rays[:, 2]) < 1e-12):
        raise ValueError("Rectification crosses the perspective horizon.")
    return (rays[:, :2] / rays[:, 2:]).reshape(-1, 1, 2)


def rectify_maps(K, D, R, P, size, kind=cv2.CV_16SC2, *, lens_model="fisheye"):
    check_model(lens_model)
    function = (
        cv2.fisheye.initUndistortRectifyMap
        if lens_model == "fisheye"
        else cv2.initUndistortRectifyMap
    )
    return function(K, D, R, P, size, kind)


def fit_intrinsics(objects, images, size, *, initial=None, lens_model="fisheye"):
    check_model(lens_model)
    if lens_model == "fisheye":
        return fit_fisheye(objects, images, size, initial=initial)
    flags = cv2.CALIB_RATIONAL_MODEL if lens_model == "rational" else 0
    K, D = (None, None) if initial is None else (initial[0].copy(), initial[1].copy())
    if initial is not None:
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    result = cv2.calibrateCamera(
        [np.asarray(x, dtype=np.float32).reshape(-1, 1, 3) for x in objects],
        [np.asarray(x, dtype=np.float32).reshape(-1, 1, 2) for x in images],
        size,
        K,
        D,
        flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9),
    )
    rms, K, D, rotations, translations = result
    return rms, K, D.reshape(-1, 1)[: 8 if lens_model == "rational" else 5], rotations, translations


def check_lens(K, D, size, lens_model, max_angle_deg=None):
    """Reject folding radial mappings in the sensor's usable forward domain.

    ``max_angle_deg`` (fisheye only) limits that domain to the off-axis angles the training
    data qualified (see ``qualified_angle_deg``); without it the whole forward hemisphere
    (90 deg) must be fold-free, as for every model saved before this limit existed."""
    check_model(lens_model)
    if (
        np.shape(K) != (3, 3)
        or not np.isfinite(K).all()
        or len(size) != 2
        or any(type(x) is not int or x <= 0 for x in size)
    ):
        raise ValueError("Expected a finite 3 by 3 camera matrix and positive integer image size.")
    expected = {"fisheye": 4, "pinhole": 5, "rational": 8}[lens_model]
    if D.size != expected or not np.isfinite(D).all():
        raise ValueError(f"Expected {expected} finite {lens_model} distortion coefficients.")
    if not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
        raise ValueError("Expected a camera matrix with zero skew and last row [0, 0, 1].")
    if min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Fitted focal lengths must be positive.")
    from numpy.polynomial import Polynomial as Poly

    if lens_model == "fisheye":
        top = np.pi / 2 if max_angle_deg is None else np.radians(min(90.0, float(max_angle_deg)))
        limit = top ** 2
        derivative = Poly(np.r_[1.0, np.ravel(D) * [3, 5, 7, 9]])
        checks = [derivative]
    else:
        corners = np.array(
            [[0.0, 0.0], [size[0] - 1.0, 0.0], [0.0, size[1] - 1.0], [size[0] - 1.0, size[1] - 1.0]]
        )
        xy = normalized_points(corners, K, D, lens_model=lens_model).reshape(-1, 2)
        limit = float(np.max(np.sum(xy**2, axis=1)))
        d = D.ravel()
        numerator = Poly([1.0, d[0], d[1], d[4]])
        denominator = Poly([1.0, *d[5:8]]) if lens_model == "rational" else Poly([1.0])
        derivative = numerator * denominator + Poly([0.0, 2.0]) * (
            numerator.deriv() * denominator - numerator * denominator.deriv()
        )
        checks = [numerator, denominator, derivative]
    for polynomial in checks:
        extrema = [0.0, limit]
        extrema.extend(
            float(x.real)
            for x in polynomial.deriv().roots()
            if abs(x.imag) < 1e-8 and 0 < x.real < limit
        )
        if min(polynomial(extrema)) <= 0:
            raise ValueError("Distortion mapping folds within the qualified forward image domain.")


# A fisheye model is qualified a little beyond its outermost training corner: the 4-term
# polynomial is unconstrained past the data and may bend back (5 Nov 2026 local camera at
# 1920x1200 per eye: right-eye data to 61 deg, a fold at 84.5 deg). Far-corner training
# extends the data, and with it the qualified domain.
QUALIFIED_MARGIN_DEG = 5.0


def qualified_angle_deg(K, D, pixels):
    """The off-axis angle (deg) up to which a fisheye model must be fold-free: the largest
    angle among ``pixels`` (original-sensor corners) plus QUALIFIED_MARGIN_DEG, at most 90.

    A corner beyond the polynomial's first fold cannot be inverted; then the whole forward
    hemisphere is required (and the fold is rejected), never a smaller domain."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    k = np.asarray(D, dtype=np.float64).ravel()
    if not len(pixels):
        return 90.0
    distorted = np.linalg.norm((pixels - K[:2, 2]) / [K[0, 0], K[1, 1]], axis=1)
    theta = np.linspace(0.0, np.pi / 2, 9001)
    mapped = theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
    rising = np.diff(mapped) > 0
    end = len(theta) if rising.all() else int(np.argmin(rising)) + 1
    if distorted.max() > mapped[:end].max():
        return 90.0
    largest = float(np.degrees(np.interp(distorted.max(), mapped[:end], theta[:end])))
    return min(90.0, largest + QUALIFIED_MARGIN_DEG)
