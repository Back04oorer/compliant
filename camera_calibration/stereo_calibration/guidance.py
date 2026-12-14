"""Explainable movement goals and capture debounce, separate from accuracy checks.

The tolerances below are operator-interface heuristics, not accuracy guarantees.
They normalize motion by board size so changing preview resolution cannot change capture.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .calibration import MIN_FIT_VIEWS, QUADRANTS, WIDE_ANGLE_MIN_CORNERS, wide_angle_counts
from .lenses import normalized_points, project_points
from .validation import board_pose


@dataclass(frozen=True)
class Goal:
    key: str
    title: str
    instruction: str
    kind: str
    target: tuple[float, float] | None = None
    radius: float | None = None  # Optional original-pixel tolerance for a diagnostic target.


# A true circle in sensor pixels, scaled by the shorter image dimension.
POSITION_RADIUS = 0.10
SCALE_NOVELTY = 0.14  # Difference in log apparent board scale.


def position_radius(image_size):
    return POSITION_RADIUS * min(image_size)


def inside_target(signature, target, *, radius=None):
    size = np.asarray(signature["image_size"])
    offset = (np.asarray([signature["x"], signature["y"]]) - target) * size
    return float(np.linalg.norm(offset)) <= (position_radius(size) if radius is None else radius)

POSITIONS = [
    ("centre", 0.5, 0.5),
    ("upper-left", 0.2, 0.2),
    ("top", 0.5, 0.2),
    ("upper-right", 0.8, 0.2),
    ("right", 0.8, 0.5),
    ("lower-right", 0.8, 0.8),
    ("bottom", 0.5, 0.8),
    ("lower-left", 0.2, 0.8),
    ("left", 0.2, 0.5),
]
PATTERN_GOALS = [
    Goal(
        name,
        name.replace("-", " ").title(),
        "Move the white cross inside the blue circle in the left view. "
        "Tilting is allowed. Keep the pattern visible in both views.",
        "position",
        (x, y),
    )
    for name, x, y in POSITIONS
] + [
    Goal(
        "near",
        "Come closer",
        "Bring the board closer until it appears about one-third larger.",
        "near",
    ),
    *[
        Goal(
            f"tilt-{edge}",
            f"Tilt {edge} edge",
            f"Bring the printed {edge} edge toward the cameras. Keep the pattern visible in both views.",
            edge,
        )
        for edge in ("left", "right", "top", "bottom")
    ],
]
# Far-corner training: several distinct views must place corners beyond the wide-angle
# threshold in the same image quadrant of both eyes. Sparse corner coverage left the
# 3 November 2026 calibration unconstrained at the image corners. This is the minimum;
# readiness then requires each corner to be stable (no single view moves its stereo
# alignment by more than the stability budget) and failed checks add targeted views.
CORNER_VIEWS = 6
# A failure-triggered corner round asks for this many new views beyond those already counted.
TARGETED_CORNER_VIEWS = 3
CORNER_TARGETS = {"upper-left": (0.15, 0.15), "upper-right": (0.85, 0.15),
                  "lower-left": (0.15, 0.85), "lower-right": (0.85, 0.85)}
CORNER_GOALS = [
    Goal(
        f"corner-{name}",
        f"Far {name.replace('-', ' ')} corner",
        "Move the white cross into the blue circle so the pattern reaches into this image "
        f"corner in both views. {CORNER_VIEWS} different views are needed: change the tilt "
        "or distance between them.",
        "position",
        target,
    )
    for name, target in CORNER_TARGETS.items()
]
# Where a far-corner circle goes once a fit exists: the board centre this far off the left
# lens axis toward the image corner. Its corners then span roughly 55-80 deg, past the
# wide-angle threshold but inside the image circle: on the 5 Nov local camera at 1920x1200
# per eye (~187 deg circle) the fixed 15% targets lay 70 deg to past 90 deg off-axis, and
# views reaching ~88-90 deg could not be conditioned by OpenCV's fisheye fit.
CORNER_TARGET_DEG = 65.0


def corner_target(name, model):
    """The far-corner circle for ``name``: the fixed 15% target, or nearer the image centre
    when the fitted left lens reaches CORNER_TARGET_DEG before it (a very wide lens)."""
    fixed = CORNER_TARGETS[name]
    if model is None:
        return fixed
    width, height = model.image_size
    corner = (0.0 if name.endswith("left") else width - 1.0,
              0.0 if name.startswith("upper") else height - 1.0)
    return _capped(fixed, model, corner)


def angle_capped(target, model):
    """``target`` (normalized left image), moved toward the left lens axis along its own
    direction until it is at most CORNER_TARGET_DEG off-axis; unchanged when already inside.

    The nine check circles are fixed fractions of the image. With a decentred ~187 deg lens
    (5 Nov local camera at 1920x1200 per eye: principal point ~75 px left of and above the
    centre) the lower-right one lay 85 deg off-axis, so a board there reached the rim."""
    if model is None:
        return tuple(target)
    width, height = model.image_size
    return _capped(target, model, (target[0] * width, target[1] * height))


def _capped(fixed, model, toward):
    width, height = model.image_size
    K = np.asarray(model.K1, dtype=np.float64)
    centre = K[:2, 2]
    direction = (np.asarray(toward, dtype=np.float64) - centre) / np.array([K[0, 0], K[1, 1]])
    if not np.linalg.norm(direction):
        return tuple(fixed)
    direction /= np.linalg.norm(direction)
    angle = math.radians(CORNER_TARGET_DEG)
    ray = np.array([[[*(math.sin(angle) * direction), math.cos(angle)]]])
    try:
        pixel = project_points(ray, np.zeros(3), np.zeros(3), K, np.asarray(model.D1),
                               lens_model=getattr(model, "lens_model", "fisheye"))[0].reshape(2)
    except cv2.error:
        return tuple(fixed)
    fixed_px = np.asarray(fixed) * (width, height)
    if (not np.all(np.isfinite(pixel))
            or np.linalg.norm(pixel - centre) >= np.linalg.norm(fixed_px - centre)):
        return tuple(fixed)
    return tuple(float(v) for v in np.clip(pixel / (width, height), 0.05, 0.95))


# Work-surface training (stereo). Close-up views fix each lens; at the working distance the
# disparity is small, so a ~0.05 degree error in the relative rotation of the cameras, which
# close views cannot separate from focal length and baseline, becomes ~1% of depth. Boards
# resting on the surface constrain it where measurements are made (4 Nov rig: 1.1% -> 0.6%).
# A view counts as a surface view because it was captured in this step while resting still
# (see Hold); after the fit, placements off the surface plane are excluded and reported.
#
# The guide assumes nothing about where the surface is in the image: it may not reach the
# image centre, and rods, arms or a table edge can cover any part of the view (on the
# 5 Nov local rig the lower half of the image is off the table). Placements are spread by
# spacing instead: each new one rests at least SURFACE_SPACING of the board's own apparent
# length from every earlier one, so the rule is the same at any distance and on any layout.
SURFACE_SPACING = 0.5
SURFACE_VIEWS = 5
SURFACE_MIN_VIEWS = 3  # "No room for more": the plane needs 2 kept views; 3 allow one excluded.
SURFACE_KINDS = ("surface",)
SURFACE_GOALS = [
    Goal(
        "surface",
        "Board on the table",
        "Lay the board flat anywhere on your work surface, then let go.",
        "surface",
    ),
]
SURFACE_REQUIRED = {"surface": SURFACE_VIEWS}
TRAINING_GOALS = SURFACE_GOALS + PATTERN_GOALS + CORNER_GOALS


def board_length(signature):
    """The board's longer printed side in image pixels (signatures before this field: from
    its footprint area at the printed 7:5-like aspect)."""
    length = signature.get("board_length_px")
    if length:
        return float(length)
    return float(signature["scale"] * math.sqrt(np.prod(signature["image_size"])) * 1.2)


def surface_spacing_px(placement):
    """The minimum distance from ``placement`` (a resting signature) for a new placement."""
    return SURFACE_SPACING * board_length(placement)


def surface_spaced(signature, placements):
    """Whether the board's centre is clear of every earlier placement's spacing ring."""
    size = np.asarray(signature["image_size"], dtype=float)
    here = np.asarray([signature["x"], signature["y"]]) * size
    return all(
        float(np.linalg.norm(here - np.asarray([old["x"], old["y"]]) * size))
        >= surface_spacing_px(old)
        for old in placements
    )


def surface_goal(placed, required):
    """The surface step for the next placement. It has no target: the surface may be
    anywhere in the view, and only the operator can see where it is."""
    if placed == 0:
        instruction = ("Lay the board flat anywhere on your work surface, where you will work "
                       "most, then let go.")
    elif placed < SURFACE_VIEWS:
        instruction = ("Lay it on another part of your work surface, outside the grey rings, "
                       "then let go. Spread toward the edges of the area you will work in.")
    else:
        instruction = ("Lay it on your work surface in a new position or turned, then let go. "
                       "Green dots mark where it has already rested.")
    return Goal(
        "surface",
        f"Board on the table ({min(placed + 1, required)} of {required})",
        instruction,
        "surface",
    )


def corner_name(key):
    return key.removeprefix("corner-") if key.startswith("corner-") else None


VALIDATION_GOALS = [
    Goal(
        f"check-{name}",
        f"Check {name.replace('-', ' ')}",
        "Move the white cross inside the blue circle in the left view. Tilting is allowed. "
        + (
            "Hold near your working distance."
            if i == 0
            else (
                "Use a different distance and a gentle tilt."
                if i % 2
                else "Change the board's tilt from the last view."
            )
        ),
        "position",
        (x, y),
    )
    for i, (name, x, y) in enumerate(POSITIONS)
]


def surface_check_targets(centres):
    """Two check positions inside the work area, between its training placements.

    ``centres`` are the flat surface views' normalized left-image board centres. The
    targets are the two farthest-apart midpoints of the area's outline edges.
    """
    points = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return []
    hull = points[cv2.convexHull(points.astype(np.float32), returnPoints=False).reshape(-1)]
    if len(hull) < 3:
        middle = points.mean(axis=0)
        return [tuple(map(float, middle))] * 2
    middles = (hull + np.roll(hull, -1, axis=0)) / 2
    pairs = [(i, j) for i in range(len(middles)) for j in range(i + 1, len(middles))]
    i, j = max(pairs, key=lambda pair: np.linalg.norm(middles[pair[0]] - middles[pair[1]]))
    return [tuple(float(v) for v in np.clip(middles[k], 0.05, 0.95)) for k in (i, j)]


def validation_goals(candidate=None):
    """The guided checks a candidate must pass: nine regions plus its work-surface checks.

    A candidate may store ``region_targets``: region circles moved inward for its lens (see
    ``angle_capped``), fixed when it was frozen. Candidates without them keep the original."""
    targets = (candidate or {}).get("check_targets") or {}
    moved = (candidate or {}).get("region_targets") or {}
    regions = [replace(goal, target=tuple(moved[goal.key])) if goal.key in moved else goal
               for goal in VALIDATION_GOALS]
    return regions + [
        Goal(
            key,
            f"Check work surface {key.removeprefix('check-surface-')}",
            "Lay the board flat on the work surface with its centre in the blue circle, "
            "then let go.",
            "position",
            tuple(target),
        )
        for key, target in targets.items()
    ]


def ready_to_fit(signatures, goals):
    """Pose diversity permits a numerical attempt, not a calibration pass."""
    return (
        len(signatures) >= MIN_FIT_VIEWS
        and "centre" in goals
        and bool({"tilt-left", "tilt-right"} & goals)
        and bool({"tilt-top", "tilt-bottom"} & goals)
    )


def describe(observation, board, model=None):
    ids, left, _ = observation.common()
    return describe_points(ids, left, observation.image_size, board, model, stereo=observation)


def describe_points(ids, left, image_size, board, model=None, *, stereo=None):
    """Describe the detected board in a single view, plus stereo coverage if supplied."""
    if len(ids) < 4:
        return None
    obj = board.create().getChessboardCorners().astype(np.float64)
    outline = np.array(
        [
            [0, 0, 0],
            [board.columns * board.square_mm, 0, 0],
            [board.columns * board.square_mm, board.rows * board.square_mm, 0],
            [0, board.rows * board.square_mm, 0],
        ],
        dtype=np.float64,
    )
    board_centre = outline.mean(axis=0)
    outline_visible = True
    tilt_x = tilt_y = None
    rotation = None
    translation = None
    model_pose = model is not None
    if model_pose:
        try:
            r, t = board_pose(obj[ids], left, model.K1, model.D1, lens_model=getattr(model, "lens_model", "fisheye"))
            projected = project_points(
                np.vstack([outline, board_centre]).reshape(1, -1, 3), r, t, model.K1, model.D1, lens_model=getattr(model, "lens_model", "fisheye")
            )[0].reshape(-1, 2)
        except (ValueError, cv2.error):
            # Beyond the provisional model's range (an early fit from central views cannot
            # undistort an edge view): place the board by homography, exactly as before any
            # fit, so the views that would extend the model can still be captured. Any other
            # pose failure (a transient unsolved pose on corners the model covers) stands.
            try:
                normalized_points(left, model.K1, model.D1,
                                  lens_model=getattr(model, "lens_model", "fisheye"))
            except ValueError:
                model_pose = False
            else:
                raise
    if model_pose:
        polygon, centre = projected[:4], projected[4]
        rotation = cv2.Rodrigues(r)[0]
        translation = t.reshape(3) / 1000
        outline_visible = bool(np.all((outline @ rotation.T + t.reshape(1, 3))[:, 2] > 0))
        # Positive x: printed right edge is closer; positive y: printed bottom edge is closer.
        tilt_x = math.degrees(math.atan2(-rotation[2, 0], np.linalg.norm(rotation[:2, 0])))
        tilt_y = math.degrees(math.atan2(-rotation[2, 1], np.linalg.norm(rotation[:2, 1])))
    else:
        H, _ = cv2.findHomography(obj[ids, :2], left, method=0)
        if H is None:
            return None
        polygon = cv2.perspectiveTransform(outline[None, :, :2], H).reshape(-1, 2)
        centre = cv2.perspectiveTransform(board_centre[None, None, :2], H).reshape(2)
    if not np.all(np.isfinite(polygon)) or not np.all(np.isfinite(centre)):
        return None
    tl, tr, br, bl = polygon
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left_edge, right_edge = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    footprint = polygon if outline_visible else cv2.convexHull(left.astype(np.float32))
    scale = math.sqrt(
        abs(cv2.contourArea(footprint.astype(np.float32))) / np.prod(image_size)
    )
    # The longer printed side through the projected outline (the whole board, also when it
    # is partly hidden); from the footprint when the outline is not in front of the camera.
    board_length_px = (max((top + bottom) / 2, (left_edge + right_edge) / 2) if outline_visible
                       else 1.2 * math.sqrt(abs(cv2.contourArea(footprint.astype(np.float32)))))
    # Perspective and fisheye projection are nonlinear: averaging projected
    # vertices does not give the image of the physical pattern centre.
    centre = centre / image_size
    wide_corners = None
    if stereo is not None and model is not None and hasattr(model, "K2"):
        lens = getattr(model, "lens_model", "fisheye")
        try:
            left_counts, right_counts = (
                wide_angle_counts(getattr(stereo, f"{eye}_points"), K, D,
                                  image_size, lens_model=lens)
                for eye, K, D in (("left", model.K1, model.D1), ("right", model.K2, model.D2))
            )
            wide_corners = {key: min(left_counts[key], right_counts[key]) for key in QUADRANTS}
        except ValueError:
            wide_corners = None
    return {
        "image_size": list(image_size),
        "x": float(centre[0]),
        "y": float(centre[1]),
        "scale": scale,
        "board_length_px": float(board_length_px),
        # False: the model could not place this view (homography fallback); a refit is due.
        "model_pose": bool(model_pose),
        "skew_x": math.log(max(right_edge, 1) / max(left_edge, 1)),
        "skew_y": math.log(max(bottom, 1) / max(top, 1)),
        "roll": math.atan2((tr - tl)[1], (tr - tl)[0]),
        "tilt_x": tilt_x,
        "tilt_y": tilt_y,
        "outline": polygon.tolist() if outline_visible else [],
        # Advisory display only; this monocular estimate does not qualify a
        # stereo capture or replace the independent stereo consistency check.
        "rotation_camera": rotation.tolist() if rotation is not None and outline_visible else None,
        "translation_camera_m": translation.tolist()
        if translation is not None and outline_visible
        else None,
        "pose_shared_corners": len(ids),
        "pose_layout_rank": int(np.linalg.matrix_rank(obj[ids, :2] - obj[ids, :2].mean(axis=0))),
        # Per quadrant: corners beyond the wide-angle threshold in both eyes (needs a model).
        "wide_corners": wide_corners,
    }


def different(a, b):
    if not a or not b:
        return True
    return (
        math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 0.07
        or abs(math.log(max(a["scale"], 0.001) / max(b["scale"], 0.001))) > SCALE_NOVELTY
        or abs(a["skew_x"] - b["skew_x"]) > 0.12
        or abs(a["skew_y"] - b["skew_y"]) > 0.12
        or abs(math.atan2(math.sin(a["roll"] - b["roll"]), math.cos(a["roll"] - b["roll"])))
        > math.radians(20)
        or (
            a["tilt_x"] is not None
            and b["tilt_x"] is not None
            and max(abs(a["tilt_x"] - b["tilt_x"]), abs(a["tilt_y"] - b["tilt_y"])) > 15
        )
    )


def achieved(signature, reference_scale, *, validation=False, goals=None):
    if signature is None:
        return []
    goals = goals or (VALIDATION_GOALS if validation else TRAINING_GOALS)
    result = []
    for goal in goals:
        if goal.kind in SURFACE_KINDS:
            # Where the board rests is not visible in one pose; surface views are counted
            # from the guide step they were captured in.
            continue
        if corner_name(goal.key):
            # Counted by measured wide-angle corners in both eyes, not by the circle alone.
            good = ((signature.get("wide_corners") or {}).get(corner_name(goal.key), 0)
                    >= WIDE_ANGLE_MIN_CORNERS)
        elif goal.kind == "position":
            good = inside_target(signature, goal.target)
            if not validation and goal.key in CORNER_TARGETS:
                # A far-corner training view already covers the neighbouring corner circle;
                # asking for a separate, nearly identical view would add nothing.
                good = good or ((signature.get("wide_corners") or {}).get(goal.key, 0)
                                >= WIDE_ANGLE_MIN_CORNERS)
        elif goal.kind == "near":
            good = reference_scale is not None and signature["scale"] >= reference_scale * 1.3
        else:
            axis = "x" if goal.kind in ("left", "right") else "y"
            value = signature[f"tilt_{axis}"]
            threshold = 15.0
            if value is None:
                value, threshold = signature[f"skew_{axis}"], 0.12
            good = value * (-1 if goal.kind in ("left", "top") else 1) > threshold
        if good:
            result.append(goal.key)
    return result


def capture_ready(
    signature, previous, last_capture, done_goals, reference_scale, *, validation, goal, retry=False,
    goals=None, placements=(),
):
    """The same pose/coverage decision drives capture and the live hold cue.

    ``placements``: signatures where the board has rested on the surface."""
    if signature is None or goal is None:
        return False
    if goal.kind in SURFACE_KINDS:
        # Spread out, then not a repeat; resting is checked by Hold. Extra placements after
        # the first SURFACE_VIEWS (a failed surface check) need only be new: the surface may
        # have no room left for spaced ones.
        if len(placements) < SURFACE_VIEWS and not surface_spaced(signature, placements):
            return False
        return all(different(signature, old) for old in previous) and different(
            signature, last_capture)
    if goal.key not in achieved(signature, reference_scale, validation=validation, goals=goals):
        return False
    # A retry needs a new hold interval, not a different pose. Hold resets after
    # every saved attempt and rejects repeated/out-of-order frame timestamps.
    if retry:
        return True
    if not all(different(signature, old) for old in previous):
        return False
    if not different(signature, last_capture):
        return False
    return not validation or bool(
        set(achieved(signature, reference_scale, validation=True, goals=goals)) - done_goals
    )


def live_adjustment(
    goal, signature, reference_scale, done_goals, *, ready=False, validation=False, previous=(),
    goals=None, placements=(),
):
    """An advisory next action, without adding capture gates or pose requirements."""
    current = [signature["x"], signature["y"]] if signature else None
    if ready:
        return {"kind": "ready"}
    if goal is None:
        return {"kind": "unavailable"}
    if goal.kind in SURFACE_KINDS:
        if (signature is not None and len(placements) < SURFACE_VIEWS
                and not surface_spaced(signature, placements)):
            # Inside a grey ring: too close to where it has already rested.
            return {"kind": "spread", "current": current}
        # In place: let go so it rests (or this pose repeats an earlier placement).
        return {"kind": "surface"}
    matched = set(achieved(signature, reference_scale, validation=validation, goals=goals))
    if goal.kind == "position" and goal.key not in matched:
        return {"kind": "move", "target": goal.target, "current": current}
    if signature is None:
        return {"kind": "unavailable"}
    if goal.kind in ("left", "right", "top", "bottom") and goal.key not in matched:
        return {"kind": "tilt", "edge": goal.kind}
    if goal.kind == "near" and goal.key not in matched:
        return {"kind": "distance", "direction": "closer"}
    # Already in the requested area, but this pose duplicates a saved view.
    # Combine it with an outstanding tilt when useful, otherwise vary distance.
    if not validation:
        for missing in TRAINING_GOALS:
            if missing.kind in ("left", "right", "top", "bottom") and (
                missing.key not in done_goals and missing.key not in matched
            ):
                return {"kind": "tilt", "edge": missing.kind}
    # Choose the nearer end of the already-used scale range. This direction
    # stays consistent as the operator moves, even across the "near" goal size.
    bands = []
    for old in previous:
        if old and not different(dict(signature, scale=old["scale"]), old):
            scale = math.log(max(old["scale"], 0.001))
            bands.append((scale - SCALE_NOVELTY, scale + SCALE_NOVELTY))
    merged = []
    for low, high in sorted(bands):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(high, merged[-1][1])
        else:
            merged.append([low, high])
    current_scale = math.log(max(signature["scale"], 0.001))
    direction = "closer"
    for low, high in merged:
        if low <= current_scale <= high:
            direction = "farther" if current_scale - low < high - current_scale else "closer"
            break
    return {"kind": "distance", "direction": direction}


# Resting means the whole board does not move: its rigid motion (a similarity fit of the
# corners, which averages their detection noise) must stay below this for a second. On the
# 4 Nov rig at 66 cm a resting board's rigid motion was 0.23 px typical, 0.42 px at most
# (every frame, both eyes, 8 s); single corners jitter up to ~1.2 px, so per-corner limits
# reject resting boards. A board held in the air drifts more than a pixel per second.
RESTING_MOTION_PX = 0.8
RESTING_SECONDS = 1.0


def rigid_motion(old, new):
    """Largest displacement of the board's corners under its fitted rigid (similarity) motion."""
    transform, _ = cv2.estimateAffinePartial2D(old.astype(np.float32), new.astype(np.float32),
                                               method=cv2.LMEDS)
    if transform is None:
        return float("inf")
    moved = old @ transform[:, :2].T + transform[:, 2]
    return float(np.max(np.linalg.norm(moved - old, axis=1)))


class Hold:
    """Accept one steady observation per new pose. Pause/detection loss clears the hold."""

    def __init__(self, seconds=0.7, maximum_gap=0.75, *, eyes=("left", "right")):
        self.eyes = eyes
        self.seconds = seconds
        self.maximum_gap = maximum_gap
        self.reset()

    def reset(self):
        self.anchor = None
        self.started = None
        self.last = None
        self.frames = 0
        self.best = None

    def update(self, observation, timestamp, frame, quality, *, resting=False):
        """``resting``: the board must lie still (a placement on the surface), not be held."""
        if self.last is not None and timestamp <= self.last:
            self.reset()
            # A repeated/out-of-order image is not a new stability observation.
            return 0.0, None
        if self.last is not None and timestamp - self.last > self.maximum_gap:
            self.reset()
        if self.anchor is not None:
            for eye in self.eyes:
                ids, ai, bi = np.intersect1d(
                    getattr(self.anchor, f"{eye}_ids"),
                    getattr(observation, f"{eye}_ids"),
                    return_indices=True,
                )
                old = getattr(self.anchor, f"{eye}_points")[ai]
                new = getattr(observation, f"{eye}_points")[bi]
                diagonal = np.linalg.norm(np.ptp(old, axis=0)) if len(old) else 0
                if len(ids) < 12 or (rigid_motion(old, new) > RESTING_MOTION_PX if resting else
                                     np.percentile(np.linalg.norm(new - old, axis=1), 90)
                                     > max(1.5, 0.015 * diagonal)):
                    self.reset()
                    break
        if self.anchor is None:
            self.anchor, self.started = observation, timestamp
        self.last = timestamp
        self.frames += 1
        # Keep the steadiest-looking frame: least corner position uncertainty, then sharpness.
        spread = [q.get("corner_spread_median_px") for q in quality]
        score = (-max((s for s in spread if s is not None), default=0.0),
                 min(q["sharpness"] for q in quality))
        if self.best is None or score > self.best[0]:
            self.best = (score, frame.copy(), observation, quality)
        duration = RESTING_SECONDS if resting else self.seconds
        progress = min(1.0, (timestamp - self.started) / duration)
        return progress, self.best if progress >= 1 and self.frames >= 3 else None
