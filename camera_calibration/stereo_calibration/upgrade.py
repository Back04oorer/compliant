"""One-time conversion into the current session format, with a recoverable backup."""

import copy
import fcntl
import json
import shutil
import tempfile
from pathlib import Path

from .config import BoardConfig, CameraConfig
from .session import SESSION_VERSION, Session, atomic_bytes, atomic_json, fit_snapshot, now


def upgrade_session(path, *, exclude_training=(), reason=None):
    path = Path(path).expanduser().resolve()
    exclusions = set(exclude_training)
    if exclusions and not reason:
        raise ValueError("Give an exclusion reason with --reason.")
    with (path / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Close the session's writer before upgrading it.") from error
        original = (path / "session.json").read_bytes()
        data = json.loads(original)
        version = data["version"]
        if version not in (1, 2, SESSION_VERSION):
            raise ValueError(f"Unsupported source session version: {version}")
        training = {c["id"]: c for c in data["captures"] if c["role"] == "training"}
        if exclusions - training.keys():
            raise ValueError("An excluded capture is missing or is not a training image.")
        changed = {key for key in exclusions if not training[key].get("undone")}
        if version == SESSION_VERSION and not changed:
            return {"session": str(path), "version": SESSION_VERSION, "changed": False}
        # Reuse an intact backup after interruption; never overwrite a different backup.
        backup = path.with_name(f"{path.name}.backup-before-v{SESSION_VERSION}")
        if backup.exists() and (not (backup / "session.json").is_file()
                                or (backup / "session.json").read_bytes() != original):
            raise ValueError(f"Existing backup differs from this session: {backup}")
        if not backup.exists():
            with tempfile.TemporaryDirectory(prefix=".calibration-backup-", dir=path.parent) as tmp:
                prepared = Path(tmp) / "backup"
                shutil.copytree(path, prepared, ignore=shutil.ignore_patterns(".writer.lock"))
                prepared.rename(backup)
        converted = copy.deepcopy(data)
        converted["version"] = SESSION_VERSION
        converted["board"] = BoardConfig(**data["board"]).to_dict()
        converted["camera"] = CameraConfig(**data["camera"]).to_dict()
        for candidate in converted["candidates"]:
            candidate["model"].setdefault("lens_model", converted["camera"]["lens_model"])
        counts, previous = {}, {}
        for capture in converted["captures"]:
            region = next((g for g in capture["goals"] if g.startswith("check-")), None)
            capture["region"] = region if capture["role"] == "validation" else None
            pair = (capture["candidate"], region)
            if capture["role"] == "validation":
                counts[pair] = counts.get(pair, 0) + 1
                capture["attempt"] = counts[pair]
                capture["retry_of"] = previous.get(pair) if region else None
                previous[pair] = capture["id"]
            else:
                capture["attempt"], capture["retry_of"] = None, None
            if capture.get("signature"):
                capture["signature"]["image_size"] = capture["observation"]["image_size"]
            if capture["id"] in exclusions:
                capture.update(undone=True, exclusion_reason=reason)
        converted["events"].append({
            "at": now(), "event": "upgrade_session", "from_version": version,
            "to_version": SESSION_VERSION, "excluded_training": sorted(exclusions),
            "reason": reason, "backup": str(backup),
        })
        # Prepare the fit and reports away from the original manifest. Publishing
        # new result files first is safe: they are invisible until the manifest commits.
        with tempfile.TemporaryDirectory(prefix=".calibration-upgrade-", dir=path.parent) as tmp:
            stage = Path(tmp)
            atomic_json(stage / "session.json", converted)
            reference = path / "physical_references.json"
            if reference.exists():
                shutil.copy2(reference, stage / reference.name)
            session = Session(stage)
            try:
                if data["current_candidate"] is not None or changed:
                    session.new_round(reason="Session upgraded; verify the new fit in all nine regions.")
                    session.accept_fit(fit_snapshot(session.training_snapshot()))
                    session.validate()
                    readiness = session.candidate["diagnostics"]["readiness"]
                    if readiness["passed"]:
                        session.phase("validating")
                    else:
                        session.new_round(readiness["suggested_goals"], reason=readiness["reason"])
                else:
                    session.save()
                candidate = session.data["candidates"][-1]["id"] if session.data["candidates"] else None
                next_step = session.data["phase"]
            finally:
                session.close()
            results = stage / "results"
            if results.exists():
                for source in results.rglob("*"):
                    if source.is_file():
                        destination = path / source.relative_to(stage)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        atomic_bytes(destination, source.read_bytes())
            atomic_bytes(path / "session.json", (stage / "session.json").read_bytes())
        return {"session": str(path), "version": SESSION_VERSION, "changed": True,
                "backup": str(backup), "candidate": candidate,
                "excluded_training": sorted(exclusions),
                "next_step": next_step,
                "fresh_verification_required": candidate is not None}
