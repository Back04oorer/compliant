"""Label stationary diagnostic holds without fitting or judging calibration accuracy.

Reuse the normal position hints and Hold stability check. Pose/size tolerances are
collection heuristics; neither residuals nor calibration pass/fail enter this guide.
"""

import copy
import math

import cv2
import numpy as np

from .guidance import Goal, Hold, describe, inside_target
from .observations import Observation, usable

SETTLE_SECONDS = 3.0
SAMPLE_SECONDS = 5.0
SAMPLE_SPACING = 0.5


class DiagnosticGuide:
    def __init__(self, board, model, captures):
        self.board, self.model = board, model
        self.references = []
        for region, corner in (("upper-left", (0, 0)), ("lower-right", (1, 1))):
            choices = []
            for capture in captures:
                if capture.get("region") != f"check-{region}" or capture.get("undone"):
                    continue
                observation = Observation.from_dict(capture["observation"])
                if observation.image_size != model.image_size or not usable(observation, board)[0]:
                    continue
                try:
                    signature = describe(observation, board, model)
                except (cv2.error, ValueError):
                    continue
                if signature and signature.get("rotation_camera") is not None:
                    distance = np.linalg.norm(np.array([signature["x"], signature["y"]]) - corner)
                    choices.append((distance, capture["id"], signature))
            if not choices:
                raise ValueError(f"Guided diagnostics need a saved measurable {region} check.")
            _, source, signature = min(choices, key=lambda item: item[0])
            self.references.append({"region": region, "source_capture": source,
                                    "signature": signature})
        self.hold = Hold(seconds=SETTLE_SECONDS + SAMPLE_SECONDS)
        self.index = 0
        self.started = False
        self.stopped = False
        self.completed = []
        self.pair_reference = None
        self.attempt = 0
        self.samples = []
        self.sample_times = []
        self.signature = None
        self.pending = False
        self.sampled = False
        self.progress = 0.0
        self.stage = "waiting"
        self.message = "Support the board, then press Begin diagnostics."
        self.adjustment = {"kind": "unavailable"}
        self.counts = {"left": 0, "right": 0, "shared": 0}

    @property
    def done(self):
        return self.index == 4

    @property
    def active(self):
        return self.started and not self.stopped and not self.done

    @property
    def goal(self):
        if self.done:
            return None
        reference = self.references[self.index // 2]
        signature = self.pair_reference if self.index % 2 else reference["signature"]
        label = reference["region"].replace("-", " ").title()
        rotated = bool(self.index % 2)
        return Goal(
            f"diagnostic-{reference['region']}-{'rotated' if rotated else 'initial'}",
            label + (" · rotate 90°" if rotated else " · first orientation"),
            "Rotate the board 90° in its own plane, keeping the same centre, distance and tilt."
            if rotated else
            "Move the white cross into the blue circle. Match the requested size and rest the board on a rigid support.",
            "position", (signature["x"], signature["y"]), .05 * min(self.model.image_size),
        )

    def metadata(self):
        return {"references": self.references, "settle_seconds": SETTLE_SECONDS,
                "sample_seconds": SAMPLE_SECONDS, "sample_spacing_seconds": SAMPLE_SPACING,
                "minimum_samples": 5, "verification_credit": False,
                "selection": "Position, comparable size/orientation and shared-corner stability only; no residual gate."}

    def start(self):
        if self.started or self.stopped:
            raise ValueError("This diagnostic run has already started or stopped.")
        self.started = True
        self.stage = "positioning"
        self.message = self.goal.instruction

    def stop(self, reason="Recording stopped before all four holds were completed."):
        self.stopped = True
        self.hold.reset()
        self.progress = 0.0
        self.stage = "stopped"
        self.message = reason

    def _reset(self):
        if self.hold.started is not None:
            self.attempt += 1
        self.hold.reset()
        self.samples, self.sample_times = [], []
        self.progress = 0.0
        self.pending = False

    def interrupt(self, reason):
        if self.active:
            self._reset()
            self.sampled = False
            self.stage = "positioning"
            self.message = reason
            self.adjustment = {"kind": "unavailable"}

    def _centre(self, signature):
        centre = self.board.create().getChessboardCorners().mean(axis=0) / 1000
        return (np.asarray(signature["rotation_camera"]) @ centre
                + signature["translation_camera_m"])

    def update(self, observation, signature, packet, quality):
        self.counts = {"left": len(observation.left_ids), "right": len(observation.right_ids),
                       "shared": len(observation.common()[0])}
        self.sampled = False
        if not self.active:
            return self.state()
        self.signature = copy.deepcopy(signature)
        self.stage = "positioning"
        self.adjustment = {"kind": "unavailable"}
        valid, reason = usable(observation, self.board)
        if (not valid or observation.image_size != self.model.image_size or not signature
                or signature.get("rotation_camera") is None):
            self._reset()
            self.message = (f"Shared corners {self.counts['shared']}/12. "
                            "Show more of the pattern to both cameras; adjust its support or tilt."
                            if self.counts["shared"] < 12 else reason if not valid else
                            "A measurable pose at the saved resolution is needed.")
            return self.state()
        goal = self.goal
        if not inside_target(signature, goal.target, radius=goal.radius):
            self._reset()
            self.adjustment = {"kind": "move", "target": goal.target,
                               "current": [signature["x"], signature["y"]]}
            self.message = "Move the white cross into the blue circle in the left image."
            return self.state()
        reference = self.pair_reference if self.index % 2 else self.references[self.index // 2]["signature"]
        ratio = signature["scale"] / reference["scale"]
        tolerance = 1.18 if self.index % 2 else 1.25
        if not 1 / tolerance <= ratio <= tolerance:
            self._reset()
            direction = "closer" if ratio < 1 else "farther"
            self.adjustment = {"kind": "distance", "direction": direction}
            self.message = f"Move the supported board {direction} to match the reference size. Use a prop if the tabletop is too far away."
            return self.state()
        if self.index % 2:
            old, current = (np.asarray(s["rotation_camera"]) for s in (reference, signature))
            normal_angle = math.degrees(math.acos(np.clip(old[:, 2] @ current[:, 2], -1, 1)))
            turn = math.degrees(math.acos(np.clip(old[:, 0] @ current[:, 0], -1, 1)))
            distance = np.linalg.norm(self._centre(reference) - self._centre(signature))
            if normal_angle > 12 or distance > max(.025, .07 * np.linalg.norm(self._centre(reference))):
                self._reset()
                self.message = "Restore the previous board centre, distance and tilt; rotate only within its plane."
                return self.state()
            if abs(turn - 90) > 15:
                self._reset()
                self.adjustment = {"kind": "roll", "direction": "clockwise"}
                self.message = f"Rotate 90° within the board's plane. Current change: {turn:.0f}°. Either direction is OK."
                return self.state()
        previous = self.hold.started
        self.progress, _ = self.hold.update(observation, packet.timestamp, packet.image, quality)
        if self.hold.started != previous:
            self.samples, self.sample_times = [], []
            self.attempt += 1
        if self.hold.started is None:
            self.message = "Waiting for a new camera frame."
            return self.state()
        elapsed = packet.timestamp - self.hold.started
        self.adjustment = {"kind": "ready"}
        self.stage = "settling" if elapsed < SETTLE_SECONDS else "sampling"
        if elapsed >= SETTLE_SECONDS and (not self.sample_times
                                         or packet.timestamp - self.sample_times[-1] >= SAMPLE_SPACING):
            self.samples.append(packet.sequence)
            self.sample_times.append(packet.timestamp)
            self.sampled = True
        self.pending = (elapsed >= SETTLE_SECONDS + SAMPLE_SECONDS and len(self.samples) >= 5
                        and self.sample_times[-1] - self.sample_times[0] >= SAMPLE_SECONDS)
        self.message = (f"Settling: {min(elapsed, SETTLE_SECONDS):.1f}/{SETTLE_SECONDS:g} s. Keep the support still."
                        if elapsed < SETTLE_SECONDS else
                        f"Recording hold: {min(elapsed - SETTLE_SECONDS, SAMPLE_SECONDS):.1f}/{SAMPLE_SECONDS:g} s · {len(self.samples)} spaced frames.")
        return self.state()

    def finish_frame(self):
        """Advance only after the controller confirms this frame was saved."""
        if not self.pending:
            return None
        event = {"type": "diagnostic_pose_complete", "pose": self.goal.key,
                 "attempt": self.attempt, "frame_ids": list(self.samples),
                 "sample_seconds": self.sample_times[-1] - self.sample_times[0],
                 "signature": self.signature, "verification_credit": False}
        if not self.index % 2:
            self.pair_reference = copy.deepcopy(self.signature)
        self.completed.append(event)
        self.index += 1
        self._reset()
        self.stage = "complete" if self.done else "positioning"
        self.message = ("All four diagnostic holds saved. Recording stopped; calibration unchanged."
                        if self.done else "Hold saved. " + self.goal.instruction)
        self.adjustment = {"kind": "unavailable"}
        return event

    def state(self):
        goal = self.goal
        return {"started": self.started, "active": self.active, "done": self.done and not self.stopped,
                "stage": self.stage, "step": min(self.index + 1, 4), "total": 4,
                "pose": goal.key if goal else None, "title": goal.title if goal else "Diagnostics complete",
                "instruction": goal.instruction if goal else self.message,
                "message": self.message, "counts": dict(self.counts), "attempt": self.attempt,
                "sampled": self.sampled, "sample_count": len(self.samples),
                "progress": self.progress, "completed_poses": [e["pose"] for e in self.completed],
                "steps": [{"key": f"diagnostic-{reference['region']}-{suffix}",
                           "title": reference["region"].replace("-", " ").title()
                           + (" · 90°" if suffix == "rotated" else " · initial"),
                           "done": index < self.index}
                          for index, (reference, suffix) in enumerate(
                              (r, s) for r in self.references for s in ("initial", "rotated"))],
                "verification_credit": False}
