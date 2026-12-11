"""Atomic session persistence, single-writer ownership, and candidate provenance."""

import fcntl
import json
import os
import platform
import queue
import uuid
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .calibration import MIN_FIT_VIEWS, Calibration, export, fit
from .config import BoardConfig, CameraConfig
from .observations import Observation
from .verification import (
    LEGACY_POLICY,
    VERIFICATION_POLICY,
    evaluate_saved_checks,
    quality_statuses,
)

SESSION_VERSION = 3
_FIT_PROGRESS_QUEUE = None


def configure_fit_worker(progress_queue):
    """Process-pool initializer; the queue is inherited at spawn, not per task."""
    global _FIT_PROGRESS_QUEUE
    _FIT_PROGRESS_QUEUE = progress_queue


# Reason prefix of training requests created because a numerical fit failed.
FIT_FAILURE_REASON = "The fit needs better pose support"


def now():
    return datetime.now(UTC).isoformat()


def atomic_bytes(path: Path, content: bytes):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_bytes(path, json.dumps(data, indent=2, allow_nan=False).encode())


class Session:
    def __init__(self, path, *, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        self._lock = None
        if not readonly:
            self._lock = (self.path / ".writer.lock").open("a")
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                self._lock.close()
                raise ValueError(
                    "This session is already open in another calibration process."
                ) from error
        try:
            self.data = json.loads((self.path / "session.json").read_text())
            if self.data["version"] != SESSION_VERSION:
                raise ValueError("Session needs upgrading. Run: stereo-calibrate upgrade-session PATH")
            self.board = BoardConfig(**self.data["board"])
            self.camera = CameraConfig(**self.data["camera"])
        except Exception:
            self.close()
            raise

    @classmethod
    def create(cls, path, board, camera):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        (path / "frames").mkdir()
        data = {
            "version": SESSION_VERSION,
            "created_at": now(),
            "board": board.to_dict(),
            "camera": camera.to_dict(),
            "phase": "ready",
            "current_candidate": None,
            "captures": [],
            "candidates": [],
            "events": [],
            "environment": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
            },
        }
        atomic_json(path / "session.json", data)
        return cls(path)

    def close(self):
        if self._lock is not None and not self._lock.closed:
            self._lock.close()

    def save(self):
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        atomic_json(self.path / "session.json", self.data)

    def phase(self, name):
        old = self.data["phase"]
        self.data["phase"] = name
        try:
            self.save()
        except Exception:
            self.data["phase"] = old
            raise

    def captures(self, role):
        # A check keeps its original capture-candidate ID. Reuse images from this
        # candidate and its predecessors, never results from another model.
        # Reprocessed checks reference the archived source history and remain
        # regression evidence even though those old candidates are not active here.
        current = self.candidate
        candidates = set()
        for candidate in self.data["candidates"]:
            candidates.add(candidate["id"])
            if candidate["id"] == self.data["current_candidate"]:
                break
        if current is None:
            candidates.clear()
        return [
            c
            for c in self.data["captures"]
            if c["role"] == role
            and not c.get("undone")
            and (role == "training" or c["candidate"] in candidates
                 or (current is not None and c.get("source_capture")))
        ]

    def observations(self, role):
        return [Observation.from_dict(c["observation"]) for c in self.captures(role)]

    def saved_views(self):
        """Small, durable gallery records, including checks from previous fits."""
        candidate = self.candidate
        if candidate is None and self.data.get("training_request"):
            candidate = next(reversed(self.data["candidates"]), None)
        used = set(candidate["training_captures"]) if candidate else set()
        results = {
            view["name"]: view
            for fitted in self.data["candidates"]
            for view in (fitted.get("report") or {}).get("validation_views", [])
        }
        return [
            {
                "id": capture["id"],
                "role": capture["role"],
                "status": "excluded"
                if capture.get("undone")
                else "used"
                if capture["id"] in used
                else "training"
                if capture["role"] == "training"
                else "replaced"
                if results.get(capture["id"], {}).get("superseded_by")
                else "passed" if results.get(capture["id"], {}).get("passed")
                else "failed" if capture["id"] in results else "pending",
                "region": capture.get("region"),
                "attempt": results.get(capture["id"], {}).get("attempt"),
                "superseded_by": results.get(capture["id"], {}).get("superseded_by"),
                "replaced_by_attempt": results.get(capture["id"], {}).get("replaced_by_attempt"),
                "historical": results.get(capture["id"], {}).get("reused", False),
                "failed_checks": results.get(capture["id"], {}).get("failed_checks", []),
                "exclusion_reason": capture.get("exclusion_reason"),
            }
            for capture in self.data["captures"]
        ]

    def append(self, frame, observation, *, role, frame_id, goals, signature, quality, region=None):
        if self.readonly:
            raise ValueError("Cannot capture in replay mode.")
        if role not in ("training", "validation"):
            raise ValueError("Unknown capture role.")
        if role == "validation" and self.candidate is None:
            raise ValueError("Validation requires a frozen candidate first.")
        if role == "training" and self.candidate is not None:
            raise ValueError("Start another training round before changing a frozen candidate.")
        if observation.image_size != self.camera.eye_size or frame.shape[:2] != (
            self.camera.height,
            self.camera.width,
        ):
            raise ValueError(
                "Capture resolution changed. Start a new session for another camera mode."
            )
        observation.check(self.board)
        if role == "validation":
            from .guidance import achieved, describe, validation_goals
            required = validation_goals(self.candidate)
            keys = {goal.key for goal in required}
            if region is not None and region not in keys:
                raise ValueError("Unknown verification region.")
            if region is None:
                region = next((goal for goal in goals if goal in keys), None)
            if region is None:
                try:
                    pose = describe(observation, self.board, Calibration.from_dict(self.candidate["model"]))
                    region = next(iter(achieved(pose, None, validation=True, goals=required)), None)
                except (ValueError, cv2.error):
                    pass
        previous = [c for c in self.captures("validation")
                    if role == "validation" and region and c.get("region") == region
                    and c["candidate"] == self.data["current_candidate"]]
        key = uuid.uuid4().hex[:12]
        relative = f"frames/{key}.png"
        observation.name = key
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise OSError("Could not encode the capture.")
        record = {
            "id": key,
            "frame": relative,
            "frame_id": frame_id,
            "captured_at": now(),
            "role": role,
            "region": region,
            "retry_of": previous[-1]["id"] if previous else None,
            "attempt": len(previous) + 1 if role == "validation" else None,
            "candidate": self.data["current_candidate"],
            "goals": goals,
            "signature": signature,
            "quality": quality,
            "observation": observation.to_dict(),
        }
        atomic_bytes(self.path / relative, encoded.tobytes())
        self.data["captures"].append(record)
        try:
            self.save()
        except Exception:
            self.data["captures"].pop()
            (self.path / relative).unlink(missing_ok=True)
            raise
        return record

    @property
    def candidate(self):
        return next(
            (c for c in self.data["candidates"] if c["id"] == self.data["current_candidate"]), None
        )

    def training_snapshot(self):
        return {
            "board": self.board.to_dict(),
            "lens_model": self.camera.lens_model,
            "capture_ids": [c["id"] for c in self.captures("training")],
            "observations": [c["observation"] for c in self.captures("training")],
        }

    def surface_captures(self, capture_ids=None):
        """Training captures where the board rested on the work surface."""
        return [c for c in self.captures("training") if "surface" in (c.get("goals") or [])
                and (capture_ids is None or c["id"] in set(capture_ids))]

    def accept_fit(self, result):
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        if result["capture_ids"] != self.training_snapshot()["capture_ids"]:
            raise ValueError("Training changed while fitting; the stale result was discarded.")
        model = Calibration.from_dict(result["model"])
        if model.image_size != self.camera.eye_size:
            raise ValueError("Fit image size differs from the session camera resolution.")
        if model.lens_model != self.camera.lens_model:
            raise ValueError("Fit lens model differs from the session camera model.")
        key = uuid.uuid4().hex[:12]
        candidate = {
            "id": key,
            "created_at": now(),
            "training_captures": result["capture_ids"],
            "model": result["model"],
            "diagnostics": result["diagnostics"],
            "report": None,
        }
        from .guidance import (
            VALIDATION_GOALS,
            angle_capped,
            surface_check_targets,
            validation_goals,
        )
        # Region circles beyond CORNER_TARGET_DEG off this model's left axis move inward, so a
        # board centred there stays inside a very wide lens's image circle.
        moved = {goal.key: list(angle_capped(goal.target, model)) for goal in VALIDATION_GOALS}
        candidate["region_targets"] = {key: target for key, target in moved.items()
                                       if tuple(target) != next(g.target for g in VALIDATION_GOALS
                                                                if g.key == key)}
        # Work-surface checks go between the flat surface placements of this fit.
        centres = [(c["signature"]["x"], c["signature"]["y"])
                   for c in self.surface_captures(result["capture_ids"])
                   if c.get("signature")]
        targets = surface_check_targets(centres)
        candidate["check_targets"] = {f"check-surface-{i + 1}": list(t)
                                      for i, t in enumerate(targets)}
        # New candidates always require a fresh final round; old checks remain regression evidence.
        candidate["required_fresh_goals"] = [goal.key for goal in validation_goals(candidate)]
        candidate["verification_policy"] = VERIFICATION_POLICY
        export(model, self.path / "results" / key)
        atomic_json(self.path / "results" / key / "candidate.json", candidate)
        old = self.data["current_candidate"]
        request = self.data.pop("training_request", None)
        self.data["candidates"].append(candidate)
        self.data["current_candidate"] = key
        try:
            self.save()
        except Exception:
            self.data["candidates"].pop()
            self.data["current_candidate"] = old
            if request is not None:
                self.data["training_request"] = request
            raise

    def validate(self):
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        candidate = self.candidate
        if candidate is None:
            raise ValueError("Fit a calibration before validation.")
        captures = self.captures("validation")
        if set(candidate["training_captures"]).intersection(c["id"] for c in captures):
            raise ValueError("A check image cannot also belong to the fit.")
        from .guidance import validation_goals
        from .physical import surface_plane
        model = Calibration.from_dict(candidate["model"])
        surface_training = self.surface_captures(candidate["training_captures"])
        plane = surface_plane([Observation.from_dict(c["observation"]) for c in surface_training],
                              model, self.board) if candidate.get("check_targets") else None
        report = evaluate_saved_checks(
            captures,
            model,
            self.board,
            candidate["id"],
            policy=candidate.get("verification_policy") or LEGACY_POLICY,
            goals=validation_goals(candidate),
            surface=plane,
        )
        report.update(
            candidate=candidate["id"], board=self.board.to_dict(), camera=self.camera.to_dict()
        )
        report["readiness"] = candidate["diagnostics"].get("readiness")
        report.update(quality_statuses(report))
        report["passed"] = bool(report["passed"] and report["readiness"]
                                and report["readiness"]["passed"])
        from .physical import physical_report, size_consistency
        reference_file = self.path / "physical_references.json"
        references = json.loads(reference_file.read_text()) if reference_file.is_file() else []
        diagnostics = physical_report(self.observations("validation"),
                                      Calibration.from_dict(candidate["model"]), self.board, references)
        by_name = {view["name"]: view for view in diagnostics["views"]}
        for view in report["validation_views"]:
            view["physical"] = by_name.get(view["name"])
        fresh = [Observation.from_dict(c["observation"]) for c in captures
                 if c["candidate"] == candidate["id"] and not c.get("source_capture")]
        training = [Observation.from_dict(c["observation"]) for c in self.captures("training")
                    if c["id"] in set(candidate["training_captures"])]
        diagnostics["size_consistency"] = report["size_consistency"] = size_consistency(
            training, fresh, Calibration.from_dict(candidate["model"]), self.board)
        if plane is not None:
            from .physical import work_surface
            active = {view["name"] for view in report["validation_views"] if view.get("active")}
            surface_checks = [view for view in report["validation_views"] if view["name"] in active
                              and (view.get("region") or "").startswith("check-surface")]
            surface_ids = {v["name"] for v in surface_checks}
            square_px = [item["square_px"] for c in [*surface_training, *(
                c for c in captures if c["observation"]["name"] in surface_ids)]
                for item in c.get("quality") or [] if item.get("square_px")]
            centres = [(c["signature"]["x"], c["signature"]["y"])
                       for c in surface_training if c.get("signature")]
            ended = [e for e in self.data.get("events", []) if e.get("event") == "surface_full"]
            diagnostics["work_surface"] = report["work_surface"] = work_surface(
                plane, surface_checks, square_px, self.board, centres,
                int(ended[-1]["placements"]) if ended else None)
        atomic_json(self.path / "results" / candidate["id"] / "physical_report.json", diagnostics)
        report["physical_diagnostics_available"] = True
        atomic_json(self.path / "results" / candidate["id"] / "report.json", report)
        old = candidate["report"]
        candidate["report"] = report
        try:
            self.save()
        except Exception:
            candidate["report"] = old
            raise
        return report

    def new_round(self, goal_keys=(), *, reason=None, trigger=None, corner_targets=None,
                  surface_targets=None):
        """Start a training round. ``trigger`` records why (for bounded automatic rounds);
        ``corner_targets``/``surface_targets`` raise view counts so the round needs new views."""
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        old_candidate, old_phase = self.data["current_candidate"], self.data["phase"]
        old_request = self.data.get("training_request")
        self.data["training_request"] = {
            "goals": list(goal_keys),
            "existing_captures": [c["id"] for c in self.captures("training")],
            "reason": reason,
            "trigger": trigger,
            "corner_targets": dict(corner_targets or {}),
            "surface_targets": dict(surface_targets or {}),
        }
        self.data["current_candidate"] = None
        self.data["phase"] = "collecting"
        self.data["events"].append(
            {
                "at": now(),
                "event": "additional_training",
                "candidate": old_candidate,
                "goals": list(goal_keys),
                "reason": reason,
                "trigger": trigger,
            }
        )
        try:
            self.save()
        except Exception:
            self.data["current_candidate"], self.data["phase"] = old_candidate, old_phase
            if old_request is None:
                self.data.pop("training_request", None)
            else:
                self.data["training_request"] = old_request
            self.data["events"].pop()
            raise

    def resolve_fit_request(self, reason):
        """Close a training request that only asked for support after a failed numerical fit,
        once a fit succeeds. Requests from verification (with a trigger) are never closed."""
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        request = self.data.get("training_request")
        if not request or request.get("trigger") is not None or not str(
                request.get("reason") or "").startswith(FIT_FAILURE_REASON):
            return False
        self.data.pop("training_request")
        self.data["events"].append({"at": now(), "event": "training_request_resolved",
                                    "goals": list(request["goals"]), "reason": reason})
        try:
            self.save()
        except Exception:
            self.data["events"].pop()
            self.data["training_request"] = request
            raise
        return True

    def end_surface(self, placements):
        """Record that the work surface has no room for more spaced resting placements."""
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        self.data["events"].append({"at": now(), "event": "surface_full",
                                    "placements": int(placements)})
        try:
            self.save()
        except Exception:
            self.data["events"].pop()
            raise

    def undo(self):
        if self.readonly:
            raise ValueError("Replay sessions are read-only.")
        if self.candidate:
            raise ValueError("Start another training round before undoing training data.")
        captures = self.captures("training")
        if captures:
            captures[-1]["undone"] = True
            try:
                self.save()
            except Exception:
                captures[-1].pop("undone")
                raise


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_snapshot(snapshot, assess_stability=True, progress=None):
    """Process-worker entry point: its input contains training observations only."""
    observations = [Observation.from_dict(x) for x in snapshot["observations"]]
    board = BoardConfig(**snapshot["board"])
    # Progress total: an upper bound, since views the fit sets aside are not reassessed.
    total = len(observations) if assess_stability and len(observations) > MIN_FIT_VIEWS else 0

    def report(stage, completed=0, _total=None):
        completed_work = ({"left_intrinsics": 0, "right_intrinsics": 1 / 3,
                           "stereo_extrinsics": 2 / 3}.get(stage, 1 + completed))
        value = {"job": snapshot.get("job"), "stage": stage,
                 "completed_checks": completed, "total_checks": total,
                 "percent": 100 if stage == "complete" else min(99, round(100 * completed_work / (1 + total)))}
        if progress:
            progress(value)
        elif _FIT_PROGRESS_QUEUE is not None:
            try:
                _FIT_PROGRESS_QUEUE.put_nowait(value)
            except queue.Full:
                pass  # Display updates must never stall a solve or worker shutdown.

    model, diagnostics = fit(
        observations,
        board,
        lens_model=snapshot.get("lens_model", "fisheye"),
        progress=report,
    )
    if assess_stability:
        from .readiness import assess_readiness
        report("stability")
        # Stability is assessed on the views the fit used: a view set aside at the rim of the
        # image circle may have corners past 90 deg, which the model cannot undistort.
        used = [o for o in observations
                if o.name not in set(diagnostics.get("ill_conditioned_views") or [])]
        diagnostics["readiness"] = assess_readiness(
            used, board, model, progress=lambda done, count: report("stability", done, count),
        )
    report("complete", total)
    return {
        "capture_ids": snapshot["capture_ids"],
        "model": model.to_dict(),
        "diagnostics": diagnostics,
    }
