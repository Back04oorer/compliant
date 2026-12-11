"""Re-detect originals into a separate session; never rewrite source evidence."""

import copy
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .guidance import describe
from .observations import Detector, Observation
from .session import Session, atomic_bytes, atomic_json, fit_snapshot, now


def reprocess_session(source, output, *, progress=None):
    """Publish a derived v3 session only after detection, fitting and checks finish.

    Imported checks retain their original candidate association and are always
    regression evidence. Their old measurements/results remain in the source
    session and an exact archived source manifest, not in the new fit history.
    """
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output session directories must be separate.")
    if output.exists():
        raise ValueError("Output already exists; choose a new session directory.")
    with ExitStack() as stack:
        # Do not create or modify even a lock file in the source. A shared lock
        # excludes the application's writer while allowing other readers.
        lock_path = source / ".writer.lock"
        if lock_path.exists():
            lock = stack.enter_context(lock_path.open("rb"))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Close the source session's writer before reprocessing.") from error
        original = (source / "session.json").read_bytes()
        recorded = Session(source, readonly=True)
        stack.callback(recorded.close)
        data = recorded.data
        if data != json.loads(original):
            raise ValueError("Source session changed while reading it; retry after closing its writer.")
        if recorded.candidate:
            previous = Calibration.from_dict(recorded.candidate["model"])
            if (previous.lens_model != recorded.camera.lens_model
                    or previous.image_size != recorded.camera.eye_size):
                raise ValueError("Source candidate model or resolution differs from the session.")
        captures = data["captures"]
        ids = [c["id"] for c in captures]
        if (any(
                not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key)
                for key in ids) or len(ids) != len(set(ids))):
            raise ValueError("Source capture IDs must be unique, safe filenames.")
        if any(c["role"] not in ("training", "validation") for c in captures):
            raise ValueError("Source contains an unknown capture role.")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = stack.enter_context(
            tempfile.TemporaryDirectory(prefix=".reprocess-", dir=output.parent)
        )
        stage = Path(temporary) / "session"
        derived = Session.create(stage, recorded.board, recorded.camera)
        stack.callback(derived.close)
        provenance = {
            "source_session": str(source),
            "source_manifest_sha256": hashlib.sha256(original).hexdigest(),
            "source_candidate": data["current_candidate"],
            "reprocessed_at": now(),
            "image_sha256": {},
            "implementation_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            "environment": derived.data["environment"],
        }
        (stage / "provenance").mkdir()
        atomic_bytes(stage / "provenance" / "source-session.json", original)
        detector = Detector(recorded.board)
        for index, capture in enumerate(captures):
            key = capture["id"]
            relative = Path(capture["frame"])
            image_path = (source / relative).resolve()
            if relative.is_absolute() or not image_path.is_relative_to(source / "frames"):
                raise ValueError(f"{key}: original image must be inside the source frames directory.")
            encoded = image_path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"{key}: could not decode the original image.")
            if frame.shape[:2] != (recorded.camera.height, recorded.camera.width):
                raise ValueError(f"{key}: original image resolution differs from the session.")
            updated = copy.deepcopy(capture)
            updated["source_capture"] = {
                "session_sha256": provenance["source_manifest_sha256"], "id": key,
            }
            try:
                observation, quality = detector.observe(frame, recorded.camera.swap, full=True)
                observation.check(recorded.board)
            except (ValueError, cv2.error) as error:
                if capture["role"] == "training" and not capture.get("undone"):
                    raise ValueError(f"{key}: training re-detection failed: {error}") from error
                # Failed held-out measurements stay failed, never fall back to
                # stale coordinates or disappear from the report denominator.
                observation = Observation(key, recorded.camera.eye_size,
                                          np.empty(0, np.int32), np.empty((0, 2)),
                                          np.empty(0, np.int32), np.empty((0, 2)))
                quality = []
                updated["source_capture"]["detection_error"] = str(error)
            observation.name = key
            if observation.image_size != recorded.camera.eye_size:
                raise ValueError(f"{key}: re-detected resolution differs from the session.")
            updated.update(frame=f"frames/{key}.png", observation=observation.to_dict(),
                           quality=quality, signature=None)
            atomic_bytes(stage / updated["frame"], encoded)
            provenance["image_sha256"][key] = hashlib.sha256(encoded).hexdigest()
            derived.data["captures"].append(updated)
            if progress:
                progress({"stage": "redetection", "completed_checks": index + 1,
                          "total_checks": len(captures)})
        reference = source / "physical_references.json"
        if reference.is_file():
            content = reference.read_bytes()
            provenance["physical_references_sha256"] = hashlib.sha256(content).hexdigest()
            atomic_bytes(stage / reference.name, content)
        if "camera_actual" in data:
            derived.data["camera_actual"] = copy.deepcopy(data["camera_actual"])
        derived.data["provenance"] = provenance
        derived.data["events"].append({"at": now(), "event": "reprocess_session",
                                       "source_session": str(source),
                                       "source_manifest_sha256": provenance["source_manifest_sha256"]})
        derived.save()
        result = fit_snapshot(derived.training_snapshot(), progress=progress)
        derived.accept_fit(result)
        model = Calibration.from_dict(result["model"])
        for capture in derived.data["captures"]:
            try:
                capture["signature"] = describe(
                    Observation.from_dict(capture["observation"]), recorded.board, model,
                )
            except (ValueError, cv2.error):
                capture["signature"] = None
        report = derived.validate()
        # A frozen model is useful for diagnostics even if readiness failed.
        # Keep it available without automatically initiating another fit.
        derived.phase("validating" if result["diagnostics"]["readiness"]["passed"]
                      else "needs_attention")
        summary = {
            "session": str(output), "source_session": str(source),
            "candidate": derived.candidate["id"],
            "training_captures": len(derived.captures("training")),
            "regression_checks": len(report["validation_views"]),
            "regression_checks_passed": sum(v["passed"] for v in report["validation_views"]),
            "fit_rms_px": list(model.rms),
            "readiness_passed": result["diagnostics"]["readiness"]["passed"],
            "required_fresh_goals": report["required_fresh_goals"],
            "fresh_passed_regions": report["fresh_passed_regions"],
            "passed": report["passed"], "physical_accuracy_verified": False,
        }
        atomic_json(stage / "provenance" / "reprocessing.json", summary)
        derived.close()
        if (source / "session.json").read_bytes() != original:
            raise ValueError("Source session changed during reprocessing; no output was published.")
        # Reserve the destination exclusively, then publish the manifest last.
        # A competing output is never replaced, including an empty directory.
        output.mkdir(exist_ok=False)
        try:
            for child in stage.iterdir():
                if child.name != "session.json":
                    child.rename(output / child.name)
            (stage / "session.json").rename(output / "session.json")
        except BaseException:
            shutil.rmtree(output)
            raise
        return summary
