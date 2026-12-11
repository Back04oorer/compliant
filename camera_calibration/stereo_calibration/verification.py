"""Current regional attempts qualify a candidate; all earlier evidence stays visible."""

import cv2

from .guidance import VALIDATION_GOALS, achieved, describe
from .observations import Observation
from .physical import plane_offset, surface_tolerance_mm
from .validation import evaluate

# v4 measures the vertical epipolar check with equal-angle rectification; v5 adds the
# candidate's work-surface checks (stored in its required goals). Candidates keep the policy
# they were created under; an older candidate is never re-scored under a newer one.
VERIFICATION_POLICY = "regional_retries_v5_surface"
EQUAL_ANGLE_POLICIES = ("regional_retries_v4_equal_angle", VERIFICATION_POLICY)
LEGACY_POLICY = "regional_retries_v3"


def acceptance_metric(policy):
    return "equal_angle" if policy in EQUAL_ANGLE_POLICIES else "perspective_rectified"


def quality_statuses(report):
    """Describe the two checks without changing acceptance or historical evidence."""
    views = [v for v in report.get("validation_views", []) if v.get("active")]
    required = set(report.get("required_fresh_goals") or [g.key for g in VALIDATION_GOALS])
    readiness = report.get("readiness") or {}

    def kinds(view):
        return {issue.get("kind") for issue in view.get("issues", [])}

    native_regions = {v.get("region") for v in views if v.get("geometry_passed") is True
                      and not (kinds(v) - {"rectification"})}
    rectified_regions = {v.get("region") for v in views
                         if v.get("vertical_diagnostic_passed") is True
                         and not (kinds(v) & {"position", "measurement"})}
    geometry_failed = (report.get("fit_passed") is False or readiness.get("passed") is False
                       or any(v.get("geometry_passed") is False
                              or kinds(v) - {"rectification"} for v in views))
    rectification_failed = any(v.get("vertical_diagnostic_passed") is False
                              or kinds(v) & {"rectification", "measurement"} for v in views)
    return {
        "geometry_status": "failed" if geometry_failed else "passed" if (
            report.get("fit_passed") and readiness.get("passed") and required <= native_regions
        ) else "pending",
        "rectification_status": "failed" if rectification_failed else "passed"
        if required <= rectified_regions else "pending",
    }


def evaluate_saved_checks(captures, model, board, candidate_id, *, policy=VERIFICATION_POLICY,
                          goals=None, surface=None):
    """``goals`` are the candidate's required checks; ``surface`` is its work-surface plane,
    on which every fresh surface check must lie."""
    goals = goals or VALIDATION_GOALS
    observations = [Observation.from_dict(capture["observation"]) for capture in captures]
    report = evaluate(observations, model, board, acceptance=acceptance_metric(policy))
    keys = {goal.key for goal in goals}
    latest, attempts, previous, historical = {}, {}, {}, set()
    for capture, observation, view in zip(captures, observations, report["validation_views"]):
        region = capture.get("region")
        if region not in keys:
            region = next((key for key in capture["goals"] if key in keys), None)
        try:
            signature = describe(observation, board, model)
            matched = achieved(signature, None, validation=True, goals=goals)
        except (cv2.error, ValueError):
            signature, matched = None, []
        region = region or next(iter(matched), None)
        fresh = capture["candidate"] == candidate_id and not capture.get("source_capture")
        # Placement gates new checks, not historical images collected under a
        # different guide tolerance. Their numeric diagnostics remain available.
        if fresh and (signature is None or region not in matched):
            message = "Pattern centre is outside the requested circle or could not be estimated."
            view["passed"] = False
            view.setdefault("failed_checks", []).append(message)
            view.setdefault("issues", []).append({"kind": "position", "message": message})
        if surface and region and region.startswith("check-surface"):
            try:
                offset = plane_offset(observation, model, board, surface)
            except (ValueError, cv2.error):
                offset = None
            view["surface_offset_mm"] = offset
            if fresh and (offset is None or abs(offset) > surface_tolerance_mm(surface)):
                message = ("The board was not on the work surface "
                           + (f"({offset:+.0f} mm from it)." if offset is not None else "(no 3D position).")
                           + " Lay it flat on the surface inside the circle.")
                view["passed"] = False
                view.setdefault("failed_checks", []).append(message)
                view.setdefault("issues", []).append({"kind": "position", "message": message})
        pair = (capture["candidate"], region)
        attempts[pair] = attempts.get(pair, 0) + 1
        prior = previous.get(pair)
        # Corner sharpness at capture (older captures lack it): explains mm outliers.
        view["corner_spread_median_px"] = [
            (item or {}).get("corner_spread_median_px") for item in capture.get("quality") or []]
        view.update(
            goals=[region] if region else [], region=region,
            capture_candidate=capture["candidate"], reused=not fresh,
            attempt=attempts[pair], retry_of=prior["name"] if prior else None,
            active=bool(fresh and region), evidence="current" if fresh and region else "regression",
            superseded_by=None,
        )
        if prior is not None and region:
            prior.update(active=False, evidence="replaced", superseded_by=view["name"],
                         replaced_by_attempt=view["attempt"])
        previous[pair] = view
        if fresh and region:
            latest[region] = view
        elif region:
            historical.add(region)
    report["regions"] = []
    for goal in goals:
        view = latest.get(goal.key)
        report["regions"].append({
            "key": goal.key, "title": goal.title.removeprefix("Check "),
            "status": ("passed" if view["passed"] else "failed") if view else
                      "confirm" if goal.key in historical else "missing",
            "capture_id": view["name"] if view else None,
            "attempt": view["attempt"] if view else 0,
        })
    report["goals_complete"] = all(region["status"] == "passed" for region in report["regions"])
    report["passed"] = bool(report["fit_passed"] and report["goals_complete"])
    report["active_capture_ids"] = [view["name"] for view in latest.values()]
    report["required_fresh_goals"] = [goal.key for goal in goals]
    report["capture_ids"] = [capture["id"] for capture in captures]
    report["verification_policy"] = policy
    report["physical_accuracy_verified"] = False
    report["fresh_passed_regions"] = [key for key, view in latest.items() if view["passed"]]
    report["scope"] = (
        "Latest fresh attempt in each required region (nine image regions, plus work-surface "
        "checks for candidates trained on the surface) under the frozen calibration. "
        "Replaced attempts and previous-candidate checks remain visible history; "
        "they do not qualify this candidate. Retries are not an untouched statistical test set. "
        "Physical depth accuracy is not measured."
    )
    return report
