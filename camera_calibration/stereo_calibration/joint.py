"""Joint stereo bundle adjustment of both cameras' intrinsics, the rig transform and board poses.

Independent per-eye fits never see that both eyes observe the same board pose. At wide field
angles that leaves the two lens models mutually inconsistent even when each fits its own corners
well. This stage refines K1, D1, K2, D2, R, T and one shared left-camera board pose per view,
using every retained (possibly unequal) per-eye corner. Lens models remain explicit.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .lenses import check_lens, check_model, project_points
from .poses import board_pose

DISTORTION_SIZE = {"fisheye": 4, "pinhole": 5, "rational": 8}
INTRINSIC_SIZE = {name: 4 + size for name, size in DISTORTION_SIZE.items()}
MAX_EVALUATIONS = 200


def _pack_camera(K, D, size):
    return [np.log(K[0, 0]), np.log(K[1, 1]), K[0, 2] / size[0], K[1, 2] / size[1],
            *np.ravel(D)]


def _unpack_camera(x, size):
    K = np.array([[np.exp(x[0]), 0.0, x[2] * size[0]],
                  [0.0, np.exp(x[1]), x[3] * size[1]],
                  [0.0, 0.0, 1.0]])
    return K, np.asarray(x[4:], dtype=np.float64).reshape(-1, 1)


def _initial_pose(objects, left, right, K1, D1, K2, D2, R, T, lens_model):
    """Shared board pose in the left frame; recover it from the right eye if necessary."""
    try:
        return board_pose(objects[left[0]], left[1], K1, D1, lens_model=lens_model)
    except (ValueError, cv2.error):
        rvec, tvec = board_pose(objects[right[0]], right[1], K2, D2, lens_model=lens_model)
        rotation = R.T @ cv2.Rodrigues(rvec)[0]
        return cv2.Rodrigues(rotation)[0], R.T @ (tvec.reshape(3) - T.reshape(3))


def refine_stereo(views, objects, size, K1, D1, K2, D2, R, T, *, lens_model="fisheye",
                  max_evaluations=MAX_EVALUATIONS, qualified_deg=None):
    """Return refined (K1, D1, K2, D2, R, T) and a JSON-serializable summary.

    ``views`` is a sequence of ``((left_ids, left_pixels), (right_ids, right_pixels))``.
    Point counts and IDs may differ between eyes; no corner is added or discarded.
    """
    check_model(lens_model)
    count = DISTORTION_SIZE[lens_model]
    limits = qualified_deg or (None, None)
    for (K, D), limit in zip(((K1, D1), (K2, D2)), limits):
        check_lens(K, np.asarray(D, dtype=np.float64).reshape(-1, 1), size, lens_model, limit)
        if np.size(D) != count:
            raise ValueError(f"Expected {count} {lens_model} distortion coefficients.")
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T = np.asarray(T, dtype=np.float64).reshape(3)
    prepared = []
    for left, right in views:
        eyes = []
        for ids, pixels in (left, right):
            ids = np.asarray(ids, dtype=np.int64).reshape(-1)
            pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
            if len(ids) != len(pixels) or not np.isfinite(pixels).all():
                raise ValueError("Joint refinement needs finite pixels for every corner ID.")
            eyes.append((ids, pixels))
        if min(len(eyes[0][0]), len(eyes[1][0])) < 4:
            raise ValueError("Each joint-refinement view needs at least four corners per eye.")
        prepared.append(eyes)
    if not prepared:
        raise ValueError("Joint refinement needs at least one stereo view.")

    width = INTRINSIC_SIZE[lens_model]
    rig = 2 * width
    initial = [*_pack_camera(K1, D1, size), *_pack_camera(K2, D2, size),
               *cv2.Rodrigues(R)[0].ravel(), *(T / 1000)]
    for left, right in prepared:
        rvec, tvec = _initial_pose(objects, left, right, K1, D1, K2, D2, R, T, lens_model)
        initial.extend([*np.ravel(rvec), *(np.ravel(tvec) / 1000)])
    x0 = np.asarray(initial, dtype=np.float64)

    def unpack(x):
        A, B = _unpack_camera(x[:width], size), _unpack_camera(x[width:rig], size)
        return A, B, cv2.Rodrigues(x[rig:rig + 3])[0], x[rig + 3:rig + 6] * 1000

    def residuals(x):
        (A, a), (B, b), rotation, translation = unpack(x)
        result = []
        for i, (left, right) in enumerate(prepared):
            offset = rig + 6 + 6 * i
            rvec, tvec = x[offset:offset + 3], x[offset + 3:offset + 6] * 1000
            right_rvec = cv2.Rodrigues(rotation @ cv2.Rodrigues(rvec)[0])[0]
            right_tvec = rotation @ tvec + translation
            for (ids, pixels), K, D, r, t in ((left, A, a, rvec, tvec),
                                              (right, B, b, right_rvec, right_tvec)):
                predicted = project_points(objects[ids], r, t, K, D, lens_model=lens_model)[0]
                result.append((predicted.reshape(-1, 2) - pixels).ravel())
        return np.concatenate(result)

    rows = sum(2 * (len(left[0]) + len(right[0])) for left, right in prepared)
    sparsity = lil_matrix((rows, len(x0)), dtype=np.int8)
    row = 0
    for i, (left, right) in enumerate(prepared):
        for eye, (ids, _) in enumerate((left, right)):
            n = 2 * len(ids)
            sparsity[row:row + n, eye * width:(eye + 1) * width] = 1
            if eye:
                sparsity[row:row + n, rig:rig + 6] = 1
            sparsity[row:row + n, rig + 6 + 6 * i:rig + 12 + 6 * i] = 1
            row += n

    before = residuals(x0)
    if not np.isfinite(before).all():
        raise ValueError("Joint refinement starts from a non-finite projection.")
    solution = least_squares(
        residuals, x0, jac_sparsity=sparsity.tocsr(), x_scale="jac", method="trf",
        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_evaluations,
        # Loose inner LSMR solves take inexact steps and exhaust the evaluation budget.
        tr_options={"atol": 1e-12, "btol": 1e-12, "maxiter": 2000},
    )
    if not np.isfinite(solution.x).all() or not np.isfinite(solution.fun).all():
        raise ValueError("Joint refinement produced non-finite parameters.")
    (A, a), (B, b), rotation, translation = unpack(solution.x)
    for (K, D), limit in zip(((A, a), (B, b)), limits):
        check_lens(K, D, size, lens_model, limit)

    def rms(values):
        return float(np.sqrt(np.mean(np.sum(values.reshape(-1, 2) ** 2, axis=1))))

    final = solution.fun.reshape(-1, 2)
    row = 0
    eye_errors = ([], [])
    for left, right in prepared:
        for eye, (ids, _) in enumerate((left, right)):
            eye_errors[eye].append(final[row:row + len(ids)])
            row += len(ids)
    split = [rms(np.concatenate(values)) for values in eye_errors]
    summary = {
        "evaluations": int(solution.nfev),
        "status": int(solution.status),
        "converged": bool(solution.status > 0),
        "message": str(solution.message),
        "views": len(prepared),
        "before_rms_px": rms(before),
        "after_rms_px": rms(solution.fun),
        "after_left_rms_px": split[0],
        "after_right_rms_px": split[1],
    }
    return (A, a, B, b, rotation, translation.reshape(3, 1)), summary
