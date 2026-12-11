"""Single-writer workflow controller; camera and numerical fit have separate owners."""

import copy
import logging
import multiprocessing
import queue
import threading
import time
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2

from .calibration import WIDE_ANGLE_MIN_CORNERS, Calibration
from .camera import CameraSource, ReplaySource
from .config import DEFAULT_BOARD, BoardConfig, CameraConfig
from .detection import CORNER_SPREAD_LIMIT_PX, blurred_eyes
from .devices import check_mode, device_modes

# A provisional fit is refreshed after this many new training captures.
REFIT_EVERY = 4
# Corrective cues are held this long so tremor around a threshold cannot flip them.
CUE_HOLD_SECONDS = 1.5
STEADY_CUES = ("tilt", "distance", "roll")
from .guidance import (
    CORNER_GOALS,
    CORNER_TARGETS,
    CORNER_VIEWS,
    SURFACE_KINDS,
    SURFACE_MIN_VIEWS,
    SURFACE_REQUIRED,
    SURFACE_VIEWS,
    TARGETED_CORNER_VIEWS,
    TRAINING_GOALS,
    Hold,
    achieved,
    capture_ready,
    corner_name,
    corner_target,
    describe,
    live_adjustment,
    ready_to_fit,
    surface_goal,
    surface_spaced,
    surface_spacing_px,
    validation_goals,
)
from .inspection import inspect_observation
from .inspection_log import InspectionLog
from .live_preview import LivePreview
from .observations import Detector, Observation, usable
from .preview import Preview
from .session import FIT_FAILURE_REASON, Session, configure_fit_worker, fit_snapshot
from .validation import coverage


def blur_message(blurred):
    eyes = " and ".join(eye for eye, _ in blurred)
    worst = max(value for _, value in blurred)
    return (f"The board looks blurred in the {eyes} camera: corner positions are uncertain by "
            f"{worst:.1f} px (limit {CORNER_SPREAD_LIMIT_PX:g} px). Hold it still; if it is far "
            "away or at the very edge of the image, move it a little closer. Nothing is captured "
            "until it is sharp.")


class Controller:
    def __init__(
        self,
        board=None,
        camera=None,
        *,
        session=None,
        replay=False,
        output="sessions",
        inspection_log=None,
        inspection_images=False,
        stream_only=False,
        diagnostic_guide=False,
        pixel_format=None,
    ):
        if diagnostic_guide and (replay or not inspection_log or not inspection_images):
            raise ValueError("Guided diagnostics require live inspection recording with original images.")
        if inspection_images and not inspection_log:
            raise ValueError("Diagnostic images require an inspection log directory.")
        if stream_only and inspection_log:
            raise ValueError("Stream-only mode cannot record board inspection.")
        if inspection_log and (not session or not session.candidate):
            raise ValueError("Inspection recording requires a frozen calibration candidate.")
        self.session = session
        self.replay = replay
        self.diagnostic_only = bool(inspection_log and not replay)
        self.camera_mode = None  # A saved session's mode against what the camera offers.
        # Separate from capture pause: manual inspection may need detection
        # while paused. This mode suspends board detection.
        self.stream_only = bool(stream_only)
        self.detection_lock = threading.RLock()
        self.board = session.board if session else board or DEFAULT_BOARD
        self.camera = session.camera if session else camera or CameraConfig()
        if pixel_format and pixel_format != self.camera.pixel_format:
            # A saved session's acquisition settings are fixed. Only a diagnostic recording,
            # which writes no fit captures, may compare another format; its log records it.
            if session and not self.diagnostic_only:
                raise ValueError(
                    "This session's capture format is fixed. Use --inspection-log to compare "
                    "another pixel format without adding captures."
                )
            self.camera = replace(self.camera, pixel_format=pixel_format)
        self.output = Path(output)
        self.phase = "replay" if replay else "ready"
        if session and not replay:
            self.phase = session.data["phase"]
            if self.phase in ("fitting", "ready", "paused"):
                self.phase = "collecting"
        self.paused = bool(stream_only or (session and not replay))
        previous = session.candidate if session else None
        if not previous and session and session.data.get("training_request"):
            previous = next(reversed(session.data["candidates"]), None)
        self.model = Calibration.from_dict(previous["model"]) if previous else None
        # Training views the model's fit could not use (rim of the fisheye image circle).
        self.fit_set_aside = set(((previous or {}).get("diagnostics") or {})
                                 .get("ill_conditioned_views") or [])
        self.diagnostic_guide = None
        if diagnostic_guide:
            from .diagnostic_guide import DiagnosticGuide
            self.diagnostic_guide = DiagnosticGuide(
                self.board, self.model, session.captures("validation"),
            )
        self.last_fit_goals = set()
        self.fit_future = None
        self.seed_attempt = None  # Training views of the last fit attempt.
        self.fit_background = False  # Whether the running fit was started by seed_fit.
        self.cue = None  # (step key, corrective cue, shown since) for steady_cue.
        self.final_fit = False
        self.pool = None
        self.fit_progress_queue = None
        self.fit_progress = None
        self.fit_job = None
        self.source = ReplaySource(session) if replay else CameraSource(self.camera)
        self.detection_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='charuco-eye')
        self.detector = Detector(self.board, executor=self.detection_pool)
        self.hold = Hold()
        self.renderer = Preview()
        self.video = LivePreview()
        self.commands = queue.Queue()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.public = {}
        self.previews = {}
        self.error = None
        self.message = ("Stream only. Board detection is suspended; camera video stays live."
                        if stream_only else
                        "Show your selected board to both cameras, then start collection.")
        self.hold_progress = 0.0
        self.last_capture_at = None
        self.signatures = []
        self.corner_counts = dict.fromkeys(CORNER_TARGETS, 0)
        self.surface_counts = dict.fromkeys(SURFACE_KINDS, 0)
        self.surface_placements = []  # Poses where the board rested on the surface.
        self.stop_reason = None
        self.done_goals = set()
        self.training_done_goals = set()
        self.reference_scale = None
        self.last_capture = None
        self.observation = None
        self.inspection = None
        self.signature = None
        self.capture_eligible = False
        self.details = []
        self.sequence = -1
        self.detection_fps = 0.0
        self.timings = {}
        if (session and session.candidate and not replay and not stream_only
                and not self.diagnostic_only):
            # A candidate trained before work-surface steps keeps its own policy and checks;
            # opening it never rewrites it. New sessions collect surface views in one sitting.
            self.recheck_candidate()
            self.paused = True  # Resuming a session still starts with capture paused.
        else:
            self.refresh_progress()
        if session and not replay:
            self.camera_mode = check_mode(self.camera, device_modes(self.camera.device))
        self.inspection_log = None
        if inspection_log:
            self.inspection_log = InspectionLog(
                session.path / "diagnostics" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                if inspection_log == "auto" else inspection_log,
                {
                    "session": str(session.path),
                    "candidate": session.candidate["id"],
                    "board": self.board.to_dict(),
                    "camera": self.camera.to_dict(),
                    "model": self.model.to_dict(),
                    "candidate_passed": bool((session.candidate.get("report") or {}).get("passed")),
                    "verification_credit": False,
                    "detection": "saved_observations" if replay else "full_original_image",
                    "source": "recorded" if replay else "live",
                    "diagnostic_guide": self.diagnostic_guide.metadata() if self.diagnostic_guide else None,
                    "scope": ("Every processed frame after Begin diagnostics, including transitions and zero detections; stops after four holds. No fit captures are written."
                              if self.diagnostic_guide else
                              "Every processed detection frame, including zero detections. Camera acquisition may run faster than detection. No fit captures are written."),
                },
                save_images=inspection_images,
            )
            if self.diagnostic_only:
                self.message = "Diagnostic recording. Training and verification capture are disabled."
        self.publish()
        self.thread = threading.Thread(target=self._run, name="calibration-controller", daemon=True)

    def start(self):
        self.source.start()
        self.thread.start()

    def close(self):
        self.stop.set()
        self.source.close()
        if self.thread.is_alive():
            self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise TimeoutError("The previous session is still stopping. Please retry shortly.")
        self.detection_pool.shutdown(wait=True, cancel_futures=True)
        if self.inspection_log:
            self.inspection_log.close()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
        if self.fit_progress_queue is not None:
            self.fit_progress_queue.close()
        if self.session:
            self.session.close()

    def state(self):
        with self.lock:
            state = copy.deepcopy(self.public)
            # CameraSource opens asynchronously after initial publication.
            # Stream-only deliberately skips detector publication, so read its
            # tiny hardware metadata snapshot directly on each state request.
            state["camera_actual"] = dict(self.source.actual)
            return state

    def image(self, frame_id, mode):
        with self.lock:
            preview = self.previews.get(frame_id)
            if preview is None:
                return None
            if mode in preview:
                return preview[mode]
            record = preview.get("_record")
        if mode != "rectified" or not record or record[2] is None:
            return None
        frame, camera, model = record
        # Render only the requested viewport, at display resolution; calibration
        # and saved observations always retain the original sensor pixels.
        started = time.monotonic()
        with self.video.lock:
            encoded = Preview.encode(self.video.render(frame, camera, model, None, mode))
        with self.lock:
            if self.previews.get(frame_id) is preview:
                preview[mode] = encoded
            self.timings["preview_ms"] = (time.monotonic() - started) * 1000
        return encoded

    def live_image(self, mode, after=-1):
        with self.lock:
            source, camera, model = self.source, self.camera, self.model
            target = (self.public.get('goal') or {}).get('target')
        return self.video.image(source, camera, model, tuple(target) if target else None, mode, after)

    def command(self, action, payload=None):
        future = Future()
        self.commands.put((action, payload or {}, future))
        return future.result(timeout=30)

    def resume_detection(self):
        """Restore observation only; capture stays disarmed until requested."""
        self.stream_only = False
        if self.message.startswith("Stream only."):
            self.message = "Board detection resumed. Capture is paused."
        self.publish()

    def _suspend_detection(self):
        # The lock brackets detector processing. Acknowledgment therefore
        # means an in-flight observation can no longer republish stale results.
        self.stream_only = True  # Prevent another detector pass while draining the current one.
        with self.detection_lock:
            self.paused = True
            self.hold.reset()
            self.hold_progress = 0.0
            self.observation = self.inspection = self.signature = None
            self.capture_eligible = False
            self.details = []
            self.detection_fps = 0.0
            self.timings = {}
            self.sequence = -1
            self.last_capture_at = None
            with self.lock:
                self.previews.clear()
            self.message = "Stream only. Board detection is suspended; camera video stays live."

    def _command(self, action, payload):
        if action == "diagnostic_start":
            if not self.diagnostic_guide or not self.inspection_log or not self.inspection_log.active:
                raise ValueError("Open a new guided diagnostic recording first.")
            self.diagnostic_guide.start()
            self.inspection_log.write({"type": "diagnostic_start", "verification_credit": False})
            if self.inspection_log.error:
                self.diagnostic_guide.stop(self.inspection_log.error)
            return
        if action == "stream_only":
            if self.inspection_log and self.inspection_log.active:
                raise ValueError("Stop diagnostic recording before suspending board detection.")
            self._suspend_detection()
            return
        if action == "resume_detection":
            self.resume_detection()
            return
        if action == "stop_inspection":
            if self.diagnostic_guide and not self.diagnostic_guide.done:
                self.diagnostic_guide.stop()
            if self.inspection_log:
                self.inspection_log.close()
            return
        if self.inspection_log and self.inspection_log.active and action not in ("pause", "resume"):
            raise ValueError(
                "Stop diagnostic recording before changing calibration or camera state."
            )
        if self.diagnostic_only and action not in ("pause", "prepare_switch"):
            raise ValueError(
                "Diagnostic mode cannot change calibration or capture verification. "
                "Reopen the session without --inspection-log to resume guided capture."
            )
        if action == "prepare_switch":
            if self.fit_future:
                raise ValueError("A fit is still running. Switch sessions when it finishes.")
            self.paused = True
            if self.replay:
                self.source.playing.clear()
            self.hold.reset()
            self.hold_progress = 0.0
            return
        if self.replay:
            if action == "pause":
                self.source.playing.clear()
                self.paused = True
            elif action in ("start", "resume"):
                self.resume_detection()
                self.source.playing.set()
                self.paused = False
            else:
                raise ValueError("Replay is read-only. Only pause and resume are available.")
            return
        if action == "configure":
            if self.session:
                raise ValueError(
                    "Board and camera settings are fixed for this session. Open a new session to change them."
                )
            board = BoardConfig(**payload["board"])
            camera = CameraConfig(**payload["camera"])
            self.source.close()
            self.board, self.camera = board, camera
            self.source = CameraSource(camera)
            self.detector = Detector(board, executor=self.detection_pool)
            self.source.start()
            self.sequence = -1
            self.observation = None
            self.inspection = None
            self.signature = None
            self.capture_eligible = False
            self.details = []
            with self.lock:
                self.previews.clear()
            self.error = None
        elif action in ("start", "resume"):
            if self.source.error:
                raise ValueError(self.source.error)
            if self.session is None:
                if self.observation is None:
                    raise ValueError("Wait for a camera frame before starting.")
                valid, reason = usable(self.observation, self.board)
                if not valid:
                    raise ValueError(reason)
                name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                self.session = Session.create(self.output / name, self.board, self.camera)
                self.session.data["camera_actual"] = self.source.actual
                self.phase = "collecting"
                self.session.phase(self.phase)
            self.paused = False
            self.error = None
            if self.phase == "needs_attention" and self.session.candidate:
                # The automatic round limit was reached; retrying would only loop.
                self.paused = True
                raise ValueError(self.stop_reason or self.message)
        elif action == "pause":
            self.paused = True
        elif action == "reconnect":
            self.source.close()
            self.source = CameraSource(self.camera)
            self.source.start()
            if self.session:
                self.camera_mode = check_mode(self.camera, device_modes(self.camera.device))
            self.sequence = -1
            self.observation = None
            self.inspection = None
            self.signature = None
            self.capture_eligible = False
            self.details = []
            with self.lock:
                self.previews.clear()
            self.paused = True
            self.error = None
        elif action == "undo":
            if self.phase != "collecting" or self.fit_future:
                raise ValueError("Undo is available during training collection only.")
            self.session.undo()
            self.refresh_progress()
        elif action == "surface_full":
            if not self.surface_full_allowed():
                raise ValueError(
                    f"Ending the table step needs {SURFACE_MIN_VIEWS} resting placements first.")
            self.session.end_surface(self.surface_counts["surface"])
            self.refresh_progress()
        elif action == "fit":
            if self.session is None or self.phase != "collecting":
                raise ValueError("Collect training images before fitting.")
            self.start_fit(final=True)
        else:
            raise ValueError(f"Unknown action: {action}")
        if action in ("start", "resume", "configure"):
            self.resume_detection()
        self.hold.reset()
        self.hold_progress = 0.0

    def begin_refinement(self, *, action=None):
        """Keep the frozen fit and all checks; request only new, informative training, then refit.

        ``action`` comes from readiness.next_action: a region trigger asks for new views in that
        region (raising far-corner counts so earlier views cannot satisfy it); a stability
        trigger asks for the readiness suggestions. Rounds are counted per trigger and capped.
        """
        action = action or {}
        candidate = self.session.candidate
        readiness = (candidate or {}).get("diagnostics", {}).get("readiness")
        requested, corner_targets = [], {}
        missing_corners = [g.key for g in CORNER_GOALS if g.key not in self.training_done_goals]
        region = (action.get("region") or "").removeprefix("check-")
        surface_targets = {}
        if region.startswith("surface"):
            # A failed surface check needs new resting views on the surface, not old credit.
            surface_targets["surface"] = (max(self.surface_counts["surface"],
                                              self.surface_required("surface")) + 2)
            requested.append("surface")
        elif region in CORNER_TARGETS:
            corner_targets[region] = (max(self.corner_counts[region], self.corner_required(region))
                                      + TARGETED_CORNER_VIEWS)
            requested.append(f"corner-{region}")
        elif region:
            requested.append(region)
            # Pair the position with the least-supported tilt so the new view is not another
            # almost-identical flat board.
            counts = {g.key: 0 for g in TRAINING_GOALS if g.key.startswith("tilt-")}
            for observation in self.session.observations("training"):
                try:
                    pose = describe(observation, self.board, self.model)
                except (ValueError, cv2.error):
                    continue
                for key in achieved(pose, self.reference_scale):
                    if key in counts:
                        counts[key] += 1
            requested.append(min(counts, key=counts.get))
        if (action.get("trigger") or {}).get("kind") == "stability" and readiness:
            for key in readiness.get("suggested_goals", []):
                name = corner_name(key)
                if name:  # An unstable corner needs new views, not credit for old ones.
                    corner_targets[name] = (max(self.corner_counts[name], self.corner_required(name))
                                            + TARGETED_CORNER_VIEWS)
                requested.append(key)
        requested = list(dict.fromkeys([*requested, *missing_corners]))
        reason = action.get("reason") or "Collect varied training poses."
        if missing_corners and not region:
            names = ", ".join(corner_name(key).replace("-", " ") for key in missing_corners)
            reason = (f"Far-corner coverage is incomplete ({names}). " + reason).strip()
        self.session.new_round(requested or [g.key for g in TRAINING_GOALS], reason=reason,
                               trigger=action.get("trigger"), corner_targets=corner_targets,
                               surface_targets=surface_targets)
        self.phase = "collecting"
        self.paused = False
        self.error = None
        self.last_fit_goals = set()
        self.message = "Automatic training: follow the guide for a new pose."
        self.hold.reset()
        self.hold_progress = 0.0
        self.refresh_progress()

    def corner_required(self, name):
        request = (self.session.data.get("training_request") or {}) if self.session else {}
        return max(CORNER_VIEWS, int((request.get("corner_targets") or {}).get(name, 0)))

    def surface_required(self, kind):
        request = (self.session.data.get("training_request") or {}) if self.session else {}
        base = SURFACE_REQUIRED[kind]
        ended = self.surface_ended()
        if ended is not None:
            # The operator said the surface has no room for more spaced placements.
            base = min(base, ended)
        return max(base, int((request.get("surface_targets") or {}).get(kind, 0)))

    def surface_ended(self):
        """Placements recorded when the operator ended the surface step, or None."""
        events = self.session.data.get("events", []) if self.session else []
        ended = [event for event in events if event.get("event") == "surface_full"]
        return int(ended[-1]["placements"]) if ended else None

    def surface_full_allowed(self):
        """The "no room" action: only while spaced placements are still being requested."""
        goal = self.next_goal
        count = self.surface_counts["surface"]
        return bool(
            self.session and not self.replay and not self.validating and self.phase == "collecting"
            and goal is not None and goal.kind in SURFACE_KINDS
            and SURFACE_MIN_VIEWS <= count < SURFACE_VIEWS
            and self.surface_required("surface") <= SURFACE_VIEWS
        )

    def goal_title(self, goal):
        if goal.kind in SURFACE_KINDS and goal not in TRAINING_GOALS:
            return goal.title  # The live step already names its count.
        if goal.kind in SURFACE_KINDS:
            required = self.surface_required(goal.kind)
            return f"{goal.title} · {min(self.surface_counts[goal.kind], required)}/{required}"
        name = corner_name(goal.key)
        if name is None:
            return goal.title
        required = self.corner_required(name)
        return f"{goal.title} · {min(self.corner_counts[name], required)}/{required}"

    @property
    def validating(self):
        return (
            (self.phase in ("validating", "done", "needs_attention") or self.replay)
            and self.session
            and self.session.candidate
        )

    @property
    def goals(self):
        return validation_goals(self.session.candidate) if self.validating else TRAINING_GOALS

    @property
    def next_goal(self):
        goal = self._next_goal()
        if goal is not None and not self.validating and corner_name(goal.key):
            # On a very wide lens the fixed circle can sit at the rim of the image circle.
            return replace(goal, target=corner_target(corner_name(goal.key), self.model))
        if goal is not None and goal.kind in SURFACE_KINDS:
            # The next resting placement and its count; it has no target circle.
            return surface_goal(self.surface_counts[goal.kind], self.surface_required(goal.kind))
        return goal

    def _next_goal(self):
        if self.diagnostic_only:
            return self.diagnostic_guide.goal if self.diagnostic_guide else None
        if self.session and not self.validating:
            pending = [key for key in (self.session.data.get("training_request") or {}).get("goals", [])
                       if key not in self.done_goals]
            if pending:
                return next(g for g in self.goals if g.key == pending[0])
        if self.validating:
            pending = {
                region["key"]
                for region in (self.session.candidate.get("report") or {}).get("regions", [])
                if region["status"] in ("failed", "confirm")
            }
            if pending:
                return next(g for g in self.goals if g.key in pending)
        return next((g for g in self.goals if g.key not in self.done_goals), None)

    def refresh_progress(self):
        self.signatures = []
        self.done_goals = set()
        self.training_done_goals = set()
        self.corner_counts = dict.fromkeys(CORNER_TARGETS, 0)
        self.surface_counts = dict.fromkeys(SURFACE_KINDS, 0)
        self.surface_placements = []
        if self.session is None:
            return
        training = self.session.observations("training")
        surface_names, flat_names = set(), set()
        for capture in self.session.captures("training"):
            goals = capture.get("goals") or []
            if any(goal.startswith("surface") for goal in goals):
                # Includes an early build's propped "surface-tilt" views: not hand-held.
                surface_names.add(capture["observation"]["name"])
            for kind in set(SURFACE_KINDS) & set(goals):
                flat_names.add(capture["observation"]["name"])
                self.surface_counts[kind] += 1
        if training:
            # "Come closer" is relative to the first hand-held view, not a far surface view.
            first = next((o for o in training if o.name not in surface_names), None)
            try:
                pose = describe(first, self.board, self.model) if first else None
                self.reference_scale = pose["scale"] if pose else None
            except (ValueError, cv2.error):
                self.reference_scale = None
            for observation in training:
                try:
                    pose = describe(observation, self.board, self.model)
                    self.training_done_goals.update(achieved(pose, self.reference_scale))
                except (ValueError, cv2.error):
                    continue
                if observation.name not in self.fit_set_aside:
                    # A view the fit set aside does not support the corner it reached.
                    for name, count in ((pose or {}).get("wide_corners") or {}).items():
                        self.corner_counts[name] += int(count >= WIDE_ANGLE_MIN_CORNERS)
                if pose and observation.name in flat_names:
                    self.surface_placements.append(pose)
        # A far corner is complete only with CORNER_VIEWS distinct training views,
        # counted cumulatively across rounds (older views remain valid evidence).
        corners_done = {g.key for g in CORNER_GOALS
                        if self.corner_counts[corner_name(g.key)] >= self.corner_required(
                            corner_name(g.key))}
        surface_done = {kind for kind in SURFACE_KINDS
                        if self.surface_counts[kind] >= self.surface_required(kind)}
        self.training_done_goals -= {g.key for g in CORNER_GOALS} | set(SURFACE_KINDS)
        self.training_done_goals |= corners_done | surface_done
        role = "validation" if self.validating else "training"
        observations = self.session.observations(role)
        if role == "validation":
            # Prior checks remain regression evidence, but must not suppress a
            # fresh image of the same pose for the newly frozen candidate.
            fresh_names = {capture["observation"]["name"]
                           for capture in self.session.captures(role)
                           if capture["candidate"] == self.session.candidate["id"]
                           and not capture.get("source_capture")}
            observations = [view for view in observations if view.name in fresh_names]
        for observation in observations:
            try:
                signature = describe(observation, self.board, self.model)
            except (ValueError, cv2.error):
                signature = None
            if signature:
                self.signatures.append(signature)
                if role == "training":
                    self.done_goals.update(achieved(signature, self.reference_scale))
        if role == "validation":
            report = self.session.candidate.get("report") or {}
            self.done_goals = {
                region["key"]
                for region in report.get("regions", [])
                if region["status"] == "passed"
            }
        # A refinement round must add new observations in the failed regions.
        # Old coverage must not immediately satisfy this request again.
        request = self.session.data.get("training_request")
        if role == "training" and request:
            required = set(request["goals"])
            self.done_goals.difference_update(required)
            previous = set(request["existing_captures"])
            for capture in self.session.captures("training"):
                if capture["id"] not in previous:
                    try:
                        signature = describe(
                            Observation.from_dict(capture["observation"]), self.board, self.model
                        )
                    except (ValueError, cv2.error):
                        # E.g. a rim view the current model cannot undistort: it earns no
                        # credit, and must not stop the session from opening.
                        signature = None
                    self.done_goals.update(
                        required.intersection(achieved(signature, self.reference_scale))
                    )
        if role == "training":
            self.done_goals -= {g.key for g in CORNER_GOALS} | set(SURFACE_KINDS)
            self.done_goals |= corners_done | surface_done

    def start_fit(self, final):
        if self.fit_future:
            raise ValueError("A fit is already running.")
        if not ready_to_fit(self.signatures, self.done_goals):
            raise ValueError("First cover the centre and tilt the board about both axes.")
        if self.pool is None:
            context = multiprocessing.get_context("spawn")
            self.fit_progress_queue = context.Queue(maxsize=8)
            self.pool = ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=configure_fit_worker,
                initargs=(self.fit_progress_queue,),
            )
        self.final_fit = final
        self.fit_background = False  # seed_fit marks its own attempts.
        self.last_fit_goals = self.done_goals.copy()
        self.fit_started = time.monotonic()
        snapshot = self.session.training_snapshot()
        self.seed_attempt = tuple(snapshot["capture_ids"])
        self.fit_job = snapshot["job"] = uuid.uuid4().hex
        self.fit_progress = {"stage": "preparing", "percent": 0, "completed_checks": 0,
                             "total_checks": len(snapshot["observations"]) if final else 0}
        self.fit_future = self.pool.submit(fit_snapshot, snapshot, final)
        self.phase = "fitting"
        self.session.phase(self.phase)
        self.message = "Fitting and checking model stability. The preview remains live." if final else "Fitting initial geometry. The preview remains live."
        self.hold.reset()

    def seed_fit(self):
        """Start a provisional fit when collection has none and the training views changed.

        Far-corner steps are measured with the provisional lens model, so without one their
        views can never be captured and capture would never trigger a fit. A reopened
        session, or one whose last attempt failed, gets one attempt per set of views."""
        if (self.replay or self.stream_only or self.diagnostic_only or self.fit_future
                or self.model is not None or not self.session or self.phase != "collecting"
                or not ready_to_fit(self.signatures, self.done_goals)):
            return False
        if tuple(self.session.training_snapshot()["capture_ids"]) == self.seed_attempt:
            return False
        self.start_fit(final=False)
        self.fit_background = True
        return True

    def check_fit(self):
        if self.fit_progress_queue is not None:
            while True:
                try:
                    update = self.fit_progress_queue.get_nowait()
                except queue.Empty:
                    break
                if self.fit_future and update["job"] == self.fit_job:
                    self.fit_progress = update
        if not self.fit_future or not self.fit_future.done():
            return
        future, self.fit_future = self.fit_future, None
        try:
            result = future.result()
        except (ValueError, cv2.error) as error:
            # Numerical failures request more independent evidence. Persistence
            # and programming failures below remain visible operational errors.
            logging.getLogger(__name__).warning("Fit needs additional pose support: %s", error)
            request = self.session.data.get("training_request") or {}
            if not (request.get("trigger") is None
                    and str(request.get("reason") or "").startswith(FIT_FAILURE_REASON)):
                # One support round per run of failures: replacing it on every failure would
                # discard the views already captured toward it (and log a round each time).
                self.session.new_round(["tilt-left", "tilt-top", "near"],
                                       reason=f"{FIT_FAILURE_REASON}: {error}")
            self.phase = "collecting"
            if not self.fit_background:
                # The operator was collecting (or pressed Fit): continue with the new views.
                # A background attempt on a paused, reopened session never resumes capture.
                self.paused = False
            self.error = None
            self.message = "Add the guided tilt and distance views; fitting will retry automatically."
            self.hold.reset()
            self.hold_progress = 0.0
            self.refresh_progress()
            return
        except Exception as error:
            logging.getLogger(__name__).exception("Fit worker failed")
            self.phase = "collecting"
            self.paused = True
            self.error = f"Fit worker failed: {error}. Your captures are saved."
            self.session.phase(self.phase)
            return
        try:
            self.timings["fit_ms"] = (time.monotonic() - self.fit_started) * 1000
            self.model = Calibration.from_dict(result["model"])
            self.fit_set_aside = set(result["diagnostics"].get("ill_conditioned_views") or [])
            if not self.final_fit:
                # Support requested only because earlier fits failed is no longer needed.
                self.session.resolve_fit_request("A provisional fit succeeded.")
            self.error = None
            self.phase = "collecting"
            self.refresh_progress()
            if self.final_fit and len(self.done_goals) == len(TRAINING_GOALS):
                self.session.accept_fit(result)
                self.last_capture = None
                self.recheck_candidate()
            else:
                self.message = (
                    "Provisional geometry ready. Follow the remaining coverage and tilt goals."
                )
                if self.fit_set_aside:
                    count = len(self.fit_set_aside)
                    self.message += (
                        f" {count} view{'s' if count > 1 else ''} reached the rim of the lens's "
                        "view (about 90° off-axis) and could not be used; keep the board's outer "
                        "corners a little inside the image circle.")
                if not self.final_fit and len(self.done_goals) == len(TRAINING_GOALS):
                    # Every training goal is met (e.g. a reopened session): no further capture
                    # would trigger the final fit, so start it now.
                    self.session.phase(self.phase)
                    background = self.fit_background
                    self.start_fit(final=True)
                    self.fit_background = background  # Still not started by the operator.
                    return
            self.session.phase(self.phase)
        except Exception as error:
            logging.getLogger(__name__).exception("Calibration worker operation failed")
            self.phase = "collecting"
            if self.final_fit:
                self.paused = True
                self.error = (
                    f"Fit could not finish: {error}. Your captures are saved. "
                    "Review the solver diagnostics before changing the capture plan."
                )
            else:
                # A small, diverse seed can still be numerically insufficient.
                # Continue the planned movements and retry as coverage increases.
                self.message = "Initial geometry is not ready. Continue the movement guide."
            self.session.phase(self.phase)

    def live_pose(self, observation):
        """A partial/unsolved live detection is a missed frame, not a session failure.

        Check the existing capture requirements before asking PnP for a pose.
        Keep solver failures recoverable here; stored-view validation remains strict.
        """
        valid, reason = usable(observation, self.board)
        if not valid:
            return None, reason
        try:
            signature = describe(observation, self.board, self.model)
        except (cv2.error, ValueError):
            logging.getLogger(__name__).debug("Live board pose unavailable", exc_info=True)
            signature = None
        if signature is None:
            return None, "Board pose unclear. Adjust the angle and keep corners visible."
        return signature, reason

    def process(self, packet):
        if packet.sequence <= self.sequence:
            return  # A displayed/repeated frame cannot become a second attempt.
        started = time.monotonic()
        if packet.record:
            observation = Observation.from_dict(packet.record["observation"])
            details = packet.record["quality"]
        else:
            observation, details = self.detector.observe(
                packet.image, self.camera.swap, full=self.diagnostic_only,
            )
            observation.name = str(packet.sequence)
        self.timings["detection_ms"] = (time.monotonic() - started) * 1000
        self.timings["frame_age_ms"] = max(0, time.monotonic() - packet.timestamp) * 1000
        self.observation, self.details = observation, details
        signature, self.message = self.live_pose(observation)
        collecting = (
            not self.replay and not self.diagnostic_only and not self.paused
            and self.phase in ("collecting", "validating")
        )
        blurred = blurred_eyes(details) if collecting and signature else []
        if blurred:
            # Never start (or continue) a hold on a blurred view: ask for a sharper one.
            self.hold.reset()
            self.hold_progress = 0.0
            self.message = blur_message(blurred)
        elif collecting and signature:
            novel = self.pose_ready(signature)
            if novel:
                step = self.next_goal
                # Surface placements and surface checks: the board must rest, not be held.
                resting = bool(step and (step.kind in SURFACE_KINDS
                                         or step.key.startswith("check-surface")))
                self.hold_progress, best = self.hold.update(
                    observation, packet.timestamp, packet.image, details, resting=resting
                )
                self.message = (
                    "Hold still…" if best is None else "Checking full-resolution corners…"
                )
                if best:
                    _, image, best_observation, _ = best
                    verification_started = time.monotonic()
                    checked, quality = self.detector.observe(image, self.camera.swap, full=True)
                    self.timings["capture_verification_ms"] = (time.monotonic() - verification_started) * 1000
                    selected_signature, reason = self.live_pose(checked)
                    if blurred_eyes(quality):
                        self.message = blur_message(blurred_eyes(quality))
                    elif selected_signature:
                        goals = achieved(
                            selected_signature,
                            self.reference_scale,
                            validation=bool(self.validating),
                            goals=self.goals,
                        )
                        step = None if self.validating else self.next_goal
                        if step and step.kind in SURFACE_KINDS:
                            # Recorded as a surface view: the guide asked for one.
                            goals = [step.key, *goals]
                        # The full detector may recover a different set of corners and pose.
                        # Only this final observation can decide whether a capture is useful.
                        novel = self.pose_ready(selected_signature)
                        if novel:
                            self.session.append(
                                image,
                                checked,
                                role="validation" if self.validating else "training",
                                frame_id=int(best_observation.name),
                                goals=goals,
                                signature=selected_signature,
                                quality=quality,
                                region=self.next_goal.key if self.validating else None,
                            )
                            self.last_capture = selected_signature
                            self.last_capture_at = time.monotonic()
                            self.message = "Captured. Move to the next pose."
                            self.refresh_progress()
                            self.after_capture()
                        else:
                            self.message = (
                                "This pose is already covered. Follow the next movement cue."
                            )
                    else:
                        self.message = reason
                        signature = None
                    self.hold.reset()
                    self.hold_progress = 0.0
            else:
                self.hold.reset()
                self.hold_progress = 0.0
                step = self.next_goal
                if (step and step.kind in SURFACE_KINDS
                        and len(self.surface_placements) < SURFACE_VIEWS
                        and not surface_spaced(signature, self.surface_placements)):
                    # Too close to an earlier placement; nothing was rejected.
                    self.message = "Move the board outside the grey rings, then let go."
                else:
                    self.message = "This pose is already covered. Follow the next movement cue."
        else:
            self.hold.reset()
            self.hold_progress = 0.0
        # Recompute after a save: the guide must advance immediately instead of
        # asking the operator to hold a pose that has just been recorded.
        self.signature = signature
        self.inspection = inspect_observation(observation, self.board, self.model)
        self.inspection["source"] = "recorded" if packet.record else "live"
        self.inspection["frame_id"] = packet.sequence
        guide = self.diagnostic_guide
        diagnostic = guide.update(observation, signature, packet, details) if guide else None
        if self.inspection_log and (not guide or guide.active):
            saved = self.inspection_log.frames
            self.inspection_log.frame(packet, self.inspection, details, diagnostic=diagnostic)
            if guide:
                if self.inspection_log.error:
                    guide.stop(self.inspection_log.error)
                elif self.inspection_log.frames == saved + 1:
                    event = guide.finish_frame()
                    if event:
                        self.inspection_log.write(event)
                    if self.inspection_log.error:
                        guide.stop(self.inspection_log.error)
                    elif guide.done:
                        self.inspection_log.close()
        if guide:
            self.hold_progress = guide.progress
        self.capture_eligible = bool(not self.diagnostic_only and signature and self.pose_ready(signature))
        preview_started = time.monotonic()
        previews = self.renderer.render(
            packet.image, observation, signature, self.next_goal, self.camera, self.model,
            board=self.board, adjustment=self.current_adjustment(),
            placements=self.placement_marks(), rings=self.placement_rings(),
        )
        previews["_record"] = (packet.image, self.camera, self.model)
        self.timings["preview_ms"] = (time.monotonic() - preview_started) * 1000
        self.sequence = packet.sequence
        self.detection_fps = 1.0 / max(time.monotonic() - started, 0.001)
        with self.lock:
            self.previews[packet.sequence] = previews
            while len(self.previews) > 4:
                del self.previews[next(iter(self.previews))]

    def placement_marks(self):
        """Where the board has rested on the surface: shown during surface steps and checks."""
        goal = self.next_goal
        if not goal or not (goal.kind in SURFACE_KINDS or goal.key.startswith("check-surface")):
            return []
        return [(pose["x"], pose["y"]) for pose in self.surface_placements]

    def placement_rings(self):
        """Spacing rings around earlier placements while spaced placements are requested."""
        goal = self.next_goal
        if (not goal or goal.kind not in SURFACE_KINDS or self.validating
                or len(self.surface_placements) >= SURFACE_VIEWS):
            return []
        return [surface_spacing_px(pose) for pose in self.surface_placements]

    def pose_ready(self, signature):
        goal = self.next_goal
        retry = bool(self.validating and goal and any(
            region["key"] == goal.key and region["status"] == "failed"
            for region in (self.session.candidate.get("report") or {}).get("regions", [])
        ))
        return capture_ready(
            signature,
            self.signatures,
            self.last_capture,
            self.done_goals,
            self.reference_scale,
            validation=bool(self.validating),
            goal=goal,
            retry=retry,
            goals=self.goals,
            placements=self.surface_placements,
        )

    def recheck_candidate(self):
        """Verify the frozen fit, then take the next bounded automatic step."""
        report = self.session.validate()
        self.phase = "validating"
        self.refresh_progress()
        failures = [view for view in report["validation_views"]
                    if view["active"] and not view["passed"]]
        from .readiness import next_action
        decision = next_action(report, self.session.data.get("events", []),
                               [goal.key for goal in validation_goals(self.session.candidate)])
        self.stop_reason = None
        if decision["kind"] == "stop":
            # A round limit was reached: stop with a report instead of looping.
            self.phase = "needs_attention"
            self.paused = True
            self.hold.reset()
            self.hold_progress = 0.0
            self.stop_reason = decision["reason"]
            self.message = decision["reason"]
            self.session.phase(self.phase)
        elif decision["kind"] == "train":
            self.begin_refinement(action=decision)
        else:
            self.phase = "done" if report["passed"] else "validating"
            self.message = (
                f"Check failed: {failures[0]['region'].removeprefix('check-').replace('-', ' ')}. "
                f"Recapture attempt {failures[0]['attempt'] + 1}."
                if failures else "Follow the remaining verification circles."
            )
            self.session.phase(self.phase)

    def after_capture(self):
        if self.validating:
            self.recheck_candidate()
        elif ready_to_fit(self.signatures, self.done_goals):
            complete = len(self.done_goals) == len(TRAINING_GOALS)
            if complete or (self.model is None and self.done_goals - self.last_fit_goals):
                self.start_fit(final=complete)
            elif self.model is not None and not self.fit_future and self.provisional_refit_due():
                self.start_fit(final=False)

    def provisional_refit_due(self):
        """A provisional model fitted from early (central) views cannot measure edge views:
        refit once a capture lay beyond it, or after REFIT_EVERY new captures, so far-corner
        angles are measured with a model that covers them."""
        captures = self.session.captures("training")
        beyond = bool(captures) and (captures[-1].get("signature") or {}).get("model_pose") is False
        new = len(captures) - len(self.seed_attempt or ())
        return beyond or new >= REFIT_EVERY

    def current_adjustment(self):
        if self.diagnostic_only:
            return (self.diagnostic_guide.adjustment if self.diagnostic_guide else
                    {"kind": "unavailable", "reason": "Diagnostic observation; capture disabled."})
        goal = self.next_goal
        return self.steady_cue(goal.key if goal else None, live_adjustment(
            goal, self.signature, self.reference_scale, self.done_goals,
            ready=self.capture_eligible, validation=bool(self.validating),
            previous=[*self.signatures, self.last_capture], goals=self.goals,
            placements=self.surface_placements,
        ))

    def steady_cue(self, goal_key, cue, now=None):
        """Keep a corrective cue for CUE_HOLD_SECONDS within one step.

        Tilt, distance and roll cues are picked from thresholds that hand tremor crosses
        several times a second (live 5 Nov capture: tilt left, tilt top and farther in turn
        every ~0.5 s), restarting the animation each time. Ready, move and other cues pass
        through at once, and a new step always shows its own cue."""
        now = time.monotonic() if now is None else now
        last = self.cue
        corrective = cue.get("kind") in STEADY_CUES
        if (corrective and last and last[0] == goal_key and last[1].get("kind") in STEADY_CUES
                and now - last[2] < CUE_HOLD_SECONDS):
            return last[1]
        if not last or last[0] != goal_key or last[1] != cue:
            self.cue = (goal_key, cue, now)
        return cue

    def publish(self):
        candidate = self.session.candidate if self.session else None
        observations = self.session.observations("training") if self.session else []
        goal = self.next_goal
        request = (
            self.session.data.get("training_request")
            if self.session and self.phase in ("collecting", "fitting")
            else None
        )
        review = candidate
        if review is None and self.session and self.session.data.get("training_request"):
            review = next(reversed(self.session.data["candidates"]), None)
        report = review.get("report") if review else None
        if report is not None:
            from .verification import quality_statuses
            # Older reports gain presentation fields without rewriting old candidates.
            report = dict(report, **quality_statuses(report))
        failure = next((view for view in (report or {}).get("validation_views", [])
                        if view.get("active") and not view["passed"]
                        and (not goal or view.get("region") == goal.key)), None)
        if failure is None:
            failure = next((view for view in (report or {}).get("validation_views", [])
                            if view.get("active") and not view["passed"]), None)
        current_region = next((region for region in (report or {}).get("regions", [])
                               if goal and region["key"] == goal.key), None)
        readiness = (review or {}).get("diagnostics", {}).get("readiness")
        fresh_passes = len((report or {}).get("fresh_passed_regions", [])) if candidate else 0
        missing_keys = {g.key for g in TRAINING_GOALS} - self.training_done_goals
        if request:
            missing_keys.update(set(request["goals"]) - self.done_goals)
        missing = len(missing_keys)
        # One pose can satisfy a position and a tilt together; opposite tilts
        # require different views. Count a true lower bound, not a promised ETA.
        minimum_training = max(
            sum(g.kind == "position" and g.key in missing_keys and not corner_name(g.key)
                for g in TRAINING_GOALS),
            sum(max(0, self.corner_required(corner_name(g.key)) - self.corner_counts[corner_name(g.key)])
                for g in CORNER_GOALS if g.key in missing_keys),
            len(missing_keys & {"tilt-left", "tilt-right"}),
            len(missing_keys & {"tilt-top", "tilt-bottom"}),
            int("near" in missing_keys),
        ) + sum(max(0, self.surface_required(kind) - self.surface_counts[kind])
                for kind in SURFACE_KINDS if kind in missing_keys)
        checks = len(validation_goals(candidate)) if candidate else len(validation_goals())
        stability_score = readiness["score"] if readiness else 0.
        percent = round(45 * len(self.training_done_goals) / len(TRAINING_GOALS)
                        + 25 * stability_score + 30 * fresh_passes / checks)
        progress = {
            "percent": 100 if self.phase == "done" else min(99, percent),
            "training_remaining": 0 if self.phase == "done" else missing,
            "checks_remaining": checks - fresh_passes,
            "stability": readiness,
            "minimum_captures_remaining": 0 if self.phase == "done" else minimum_training + checks - fresh_passes,
            "scope": "Evidence progress, not a time estimate. May decrease when a refit requires fresh checks.",
        }
        state = {
            "phase": self.phase,
            "paused": self.paused,
            "diagnostic_only": self.diagnostic_only,
            "diagnostic_guide": self.diagnostic_guide.state() if self.diagnostic_guide else None,
            "stream_only": self.stream_only,
            "replay": self.replay,
            "message": self.message,
            "stop_reason": self.stop_reason,
            "error": self.error or self.source.error,
            "board": self.board.to_dict(),
            "camera": self.camera.to_dict(),
            "camera_actual": self.source.actual,
            "camera_mode": self.camera_mode,
            "configured": self.session is not None,
            "session": str(self.session.path) if self.session else None,
            "frame_id": self.sequence,
            "detection_fps": self.detection_fps,
            "timings": dict(self.timings),
            "calculation": dict(self.fit_progress, elapsed_seconds=round(time.monotonic() - self.fit_started, 1))
            if self.fit_future and self.fit_progress else None,
            "lens_model": self.camera.lens_model,
            "board_total_corners": (self.board.columns - 1) * (self.board.rows - 1),
            "hold_progress": self.hold_progress,
            "just_captured": self.last_capture_at is not None
            and time.monotonic() - self.last_capture_at < 2,
            "adjustment": self.current_adjustment(),
            "quality": self.details,
            "inspection": self.inspection,
            "inspection_recording": self.inspection_log.status() if self.inspection_log else None,
            "common_corners": len(self.observation.common()[0]) if self.observation else 0,
            "goal": {
                "key": goal.key,
                "title": self.goal_title(goal),
                "instruction": goal.instruction,
                "kind": goal.kind,
                "target": goal.target,
                "radius": goal.radius,
            }
            if goal
            else None,
            "goals": [
                {"key": g.key, "title": self.goal_title(g), "done": g.key in self.done_goals}
                for g in self.goals
            ],
            "corner_coverage": {name: {"views": count, "required": self.corner_required(name)}
                                for name, count in self.corner_counts.items()},
            "surface_coverage": {kind: {"views": count, "required": self.surface_required(kind)}
                                 for kind, count in self.surface_counts.items()},
            "surface_placements": [[pose["x"], pose["y"]] for pose in self.surface_placements],
            "surface_full_allowed": self.surface_full_allowed(),
            "surface_ended": self.surface_ended(),
            "training_count": len(observations),
            "refinement_reason": request.get("reason") if request else None,
            "failure": failure,
            "retry": bool(failure and self.phase == "validating"),
            "attempt": (current_region["attempt"] + 1) if current_region else 1,
            "can_fit": ready_to_fit(self.signatures, self.done_goals),
            "validation_count": len((report or {}).get("validation_views", [])),
            "saved_views": self.session.saved_views() if self.session else [],
            "coverage": {eye: coverage(observations, eye) for eye in ("left", "right")},
            "has_model": self.model is not None,
            "candidate": candidate["id"] if candidate else None,
            "report": report,
            "progress": progress,
            "fit_rms": list(self.model.rms) if self.model else None,
        }
        with self.lock:
            self.public = state

    def _run(self):
        try:
            while not self.stop.is_set():
                while not self.commands.empty():
                    action, payload, future = self.commands.get_nowait()
                    try:
                        self._command(action, payload)
                        self.publish()
                        future.set_result(self.state())
                    except Exception as error:
                        logging.getLogger(__name__).exception("Calibration worker operation failed")
                        future.set_exception(error)
                self.check_fit()
                self.seed_fit()
                if self.stream_only:
                    # Keep acquisition/video live while detection is suspended.
                    self.stop.wait(0.05)
                    continue
                if self.source.error:
                    if self.diagnostic_guide:
                        self.diagnostic_guide.interrupt(self.source.error)
                    self.paused = True
                    self.hold.reset()
                    self.hold_progress = 0.0
                    self.stop.wait(0.1)
                else:
                    packet = self.source.next(self.sequence)
                    if packet:
                        try:
                            with self.detection_lock:
                                if not self.stream_only:
                                    self.process(packet)
                        except Exception as error:
                            logging.getLogger(__name__).exception(
                                "Calibration worker operation failed"
                            )
                            self.error = f"Processing paused: {error}"
                            if self.diagnostic_guide:
                                self.diagnostic_guide.interrupt(self.error)
                            if self.inspection_log:
                                self.inspection_log.write(
                                    {
                                        "type": "processing_error",
                                        "frame_id": packet.sequence,
                                        "error": str(error),
                                        "diagnostic": self.diagnostic_guide.state() if self.diagnostic_guide else None,
                                    }
                                )
                            self.paused = True
                            self.hold.reset()
                            self.sequence = packet.sequence
                self.publish()
        except Exception as error:
            logging.getLogger(__name__).exception("Calibration worker operation failed")
            self.error = str(error)
            self.paused = True
            self.publish()
