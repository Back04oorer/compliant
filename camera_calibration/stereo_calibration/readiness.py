"""Measured fit sensitivity and targeted collection advice.

This is a leave-one-view-out influence diagnostic, not a confidence interval or
proof of global optimality. It uses native pixels and the observed working volume.
See docs/adaptive-calibration.md for the research basis and engineering budgets.
"""

import cv2
import numpy as np

from .calibration import MIN_FIT_VIEWS, fit, invertible
from .guidance import POSITIONS, describe
from .lenses import normalized_points, project_points
from .poses import board_pose

STABILITY_TARGET_PX = 0.5  # Half the 1 px geometric acceptance budget.


def suggested_pose_goals(signature):
    """Reinforce an influential orientation, plus its image region."""
    goals = []
    if signature:
        x, y = signature['tilt_x'], signature['tilt_y']
        if x is not None and max(abs(x), abs(y)) > 15:
            edge = ('right' if x > 0 else 'left') if abs(x) >= abs(y) else ('bottom' if y > 0 else 'top')
            goals.append(f'tilt-{edge}')
        goals.append(min(POSITIONS, key=lambda p: np.hypot(
            signature['x'] - p[1], signature['y'] - p[2]))[0])
    return goals or ['tilt-left', 'tilt-top']


def corner_pairs(observations, model):
    """Shared corners per far image corner: left pixel in that quadrant beyond the wide angle."""
    from .calibration import QUADRANTS, WIDE_ANGLE_DEG
    left = np.concatenate([o.common()[1] for o in observations])
    right = np.concatenate([o.common()[2] for o in observations])
    xy = normalized_points(left, model.K1, model.D1, lens_model=model.lens_model).reshape(-1, 2)
    wide = np.degrees(np.arctan(np.linalg.norm(xy, axis=1))) >= WIDE_ANGLE_DEG
    width, height = model.image_size
    masks = {}
    for key in QUADRANTS:
        vertical, horizontal = key.split('-')
        mask = wide & ((left[:, 1] < height / 2) == (vertical == 'upper')) & (
            (left[:, 0] < width / 2) == (horizontal == 'left'))
        if mask.any():
            masks[key] = mask
    return left, right, masks


def assess_readiness(observations, board, model, *, progress=None):
    # A view with a corner the model cannot undistort (past 90 deg off-axis, or past a fold at
    # the rim) has no measurable mapping shift; it is named, not allowed to fail the whole check.
    fitted = list(observations)  # Every leave-one-out refit keeps all other fitted views.
    unassessable = [o.name for o in fitted if not invertible(o, model)]
    observations = [o for o in fitted if o.name not in set(unassessable)]
    if len(observations) <= MIN_FIT_VIEWS:
        return {'passed': False, 'score': 0., 'method': 'leave_one_view_out',
                'unassessable_views': unassessable,
                'target_px': STABILITY_TARGET_PX, 'worst_shift_px': None, 'views': [],
                'suggested_goals': ['tilt-left', 'tilt-top'],
                'reason': 'More independent poses are needed before fit stability can be assessed.'}
    rays, base_pixels = [], []
    for eye, K, D in [('left', model.K1, model.D1), ('right', model.K2, model.D2)]:
        pixels = np.concatenate([getattr(o, f'{eye}_points') for o in observations])
        xy = normalized_points(pixels, K, D, lens_model=model.lens_model).reshape(-1, 2)
        rays.append(np.column_stack([xy, np.ones(len(xy))]))
        base_pixels.append(pixels)
    from .validation import epipolar_angle_points
    # Per far corner: how much the stereo alignment there moves when one view is omitted.
    pair_left, pair_right, corner_masks = corner_pairs(observations, model)
    base_alignment = epipolar_angle_points(pair_left, pair_right, model)
    objects = board.create().getChessboardCorners()
    cloud = []
    signatures = []
    for observation in observations:
        ids, left, _ = observation.common()
        r, t = board_pose(objects[ids], left, model.K1, model.D1, lens_model=model.lens_model)
        cloud.append(objects[ids] @ cv2.Rodrigues(r)[0].T + t.reshape(3))
        signatures.append(describe(observation, board, model))
    cloud = np.concatenate(cloud)
    baseline_projection = project_points(cloud, cv2.Rodrigues(model.R)[0], model.T,
                                         model.K2, model.D2, lens_model=model.lens_model)[0].reshape(-1, 2)
    views = []
    if progress:
        progress(0, len(observations))
    for index, observation in enumerate(observations):
        row = {'omitted_capture': observation.name,
               'suggested_goals': suggested_pose_goals(signatures[index])}
        try:
            alternative, _ = fit([o for o in fitted if o.name != observation.name], board,
                                 lens_model=model.lens_model)
            shifts = []
            for i, (K, D) in enumerate([(alternative.K1, alternative.D1),
                                        (alternative.K2, alternative.D2)]):
                changed = project_points(rays[i], np.zeros(3), np.zeros(3), K, D,
                                         lens_model=model.lens_model)[0].reshape(-1, 2)
                shifts.append(float(np.percentile(np.linalg.norm(changed - base_pixels[i], axis=1), 95)))
            changed = project_points(cloud, cv2.Rodrigues(alternative.R)[0], alternative.T,
                                     model.K2, model.D2, lens_model=model.lens_model)[0].reshape(-1, 2)
            shifts.append(float(np.percentile(np.linalg.norm(changed - baseline_projection, axis=1), 95)))
            if not np.isfinite(shifts).all():
                raise ValueError('Non-finite sensitivity estimate')
            row.update(left_mapping_p95_px=shifts[0], right_mapping_p95_px=shifts[1],
                       stereo_mapping_p95_px=shifts[2], worst_shift_px=max(shifts))
            change = epipolar_angle_points(pair_left, pair_right, alternative) - base_alignment
            row['corner_alignment_p95_px'] = {
                key: float(np.percentile(np.abs(change[mask]), 95))
                for key, mask in corner_masks.items()}
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            row.update(error=str(error), worst_shift_px=None)
        views.append(row)
        if progress:
            progress(index + 1, len(observations))
    ranked = sorted(views, key=lambda v: (v['worst_shift_px'] is None,
                                         v['worst_shift_px'] or 0), reverse=True)
    failed = [row for row in ranked if row['worst_shift_px'] is None
              or row['worst_shift_px'] > STABILITY_TARGET_PX]
    worst = ranked[0]['worst_shift_px']
    goals = list(dict.fromkeys(g for row in failed[:2] for g in row['suggested_goals']))
    components = {'left_mapping_p95_px': 'Left camera intrinsics',
                  'right_mapping_p95_px': 'Right camera intrinsics',
                  'stereo_mapping_p95_px': 'Stereo alignment'}
    weakest = max(components, key=lambda key: ranked[0][key]) if worst is not None else None
    advice = ', '.join(goal.replace('tilt-', '').replace('-', ' ') +
                       (' edge tilt' if goal.startswith('tilt-') else ' region') for goal in goals)
    # Each far corner must not depend on any single view: same budget as the global test,
    # applied to the stereo alignment (equal-angle epipolar error) of that corner's corners.
    corner_stability = {
        key: max((row['corner_alignment_p95_px'][key] for row in views
                  if key in row.get('corner_alignment_p95_px', {})), default=None)
        for key in corner_masks}
    unstable = [key for key, value in corner_stability.items()
                if value is not None and value > STABILITY_TARGET_PX]
    goals = list(dict.fromkeys([*goals, *(f'corner-{key}' for key in unstable)]))
    corner_note = ''.join(
        f' Far {key.replace("-", " ")} corner: omitting one view moves its stereo alignment by '
        f'up to {corner_stability[key]:.2f} px; add new views there.' for key in unstable)
    if unassessable:
        # Never let an unmeasured view read as part of a full pass.
        corner_note += (f' {len(unassessable)} fitted view{"s" if len(unassessable) > 1 else ""} '
                        f'({", ".join(unassessable)}) could not be assessed: corners lie beyond '
                        'the lens model\'s range, so their influence was not measured.')
    return {
        'passed': not failed and not unstable,
        'unassessable_views': unassessable,
        'corner_stability_px': corner_stability,
        'unstable_corners': unstable,
        'score': 0. if worst is None else min(1., STABILITY_TARGET_PX / max(worst, 1e-9)),
        'method': 'leave_one_view_out', 'target_px': STABILITY_TARGET_PX,
        'worst_shift_px': worst, 'views': views, 'suggested_goals': goals,
        'weakest_component': weakest, 'influential_capture': ranked[0]['omitted_capture'],
        'reason': ('A fit failed when one view was omitted; add support for the highlighted poses.' if worst is None
                   else (f'{components[weakest]}: omitting one training view shifts predicted points '
                         f'by up to {worst:.2f} px (target ≤ {STABILITY_TARGET_PX:g} px).'
                         + (f' Add varied views supporting the {advice}.' if advice else ''))
                   if failed else
                   f'Camera mappings are stable (largest single-view shift {worst:.2f} px ≤ '
                   f'{STABILITY_TARGET_PX:g} px).' + ('' if unstable else ' Stability target met.'))
                  + corner_note,
        'scope': 'P95 mapping changes over observed rays and working distances; maximum over all omitted views. '
                 'An influence test, not a statistical confidence bound or physical accuracy measurement.',
    }


# Bounded automatic workflow. A failed check gets one automatic recapture (to rule out a
# bad capture); a second calibration failure in the same region adds new training views
# there and refits. Each trigger has a round limit, after which the workflow stops with a
# report instead of looping.
MAX_REGION_ROUNDS = 2
MAX_STABILITY_ROUNDS = 3
CALIBRATION_ISSUES = {"geometry", "rectification"}


def automatic_rounds(events, trigger):
    return sum(1 for event in events
               if event.get("event") == "additional_training" and event.get("trigger") == trigger)


def next_action(report, events, region_order):
    """Decide the next automatic step after verifying a frozen candidate.

    Returns {"kind": "continue" | "train" | "stop", "trigger": ..., "reason": ...}.
    Placement and detection problems ("position", "measurement") only ask for a recapture;
    they say nothing about the calibration and never trigger training.
    """
    views = report.get("validation_views", [])
    candidate = report.get("candidate")
    repeated = []
    for view in views:
        kinds = {issue.get("kind") for issue in view.get("issues", [])}
        if (view.get("active") and not view["passed"] and view.get("attempt", 1) >= 2
                and (candidate is None or view.get("capture_candidate") == candidate)
                and kinds & CALIBRATION_ISSUES):
            repeated.append(view)
    if repeated:
        view = min(repeated, key=lambda v: region_order.index(v["region"])
                   if v.get("region") in region_order else len(region_order))
        trigger = {"kind": "region", "region": view["region"]}
        done = automatic_rounds(events, trigger)
        area = view["region"].removeprefix("check-").replace("-", " ")
        detail = "; ".join(view.get("failed_checks", [])) or "check failed"
        if done >= MAX_REGION_ROUNDS:
            return {"kind": "stop", "trigger": trigger, "view": view["name"],
                    "reason": f"The {area} check still fails after {done} targeted training "
                              f"rounds ({detail}). More views there have not fixed it, so the "
                              "calibration is not qualified in this area. The fit, checks and "
                              "history are kept."}
        return {"kind": "train", "trigger": trigger, "region": view["region"],
                "reason": f"The {area} check failed twice ({detail}). Adding new training "
                          f"views there (round {done + 1} of {MAX_REGION_ROUNDS})."}
    readiness = report.get("readiness")
    if not report.get("fit_passed", True) or not readiness or not readiness.get("passed"):
        trigger = {"kind": "stability"}
        done = automatic_rounds(events, trigger)
        reason = (readiness or {}).get("reason") or "Training residuals exceed the 1 px target."
        if done >= MAX_STABILITY_ROUNDS:
            return {"kind": "stop", "trigger": trigger,
                    "reason": f"The fit is still not stable after {done} targeted training "
                              f"rounds. {reason} The fit and history are kept."}
        return {"kind": "train", "trigger": trigger, "reason": reason}
    return {"kind": "continue"}
