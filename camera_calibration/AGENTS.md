# Repository guidance

This project calibrates single-camera intrinsics and stereo camera-to-camera
extrinsics from ChArUco observations. The dashboard captures a side-by-side stereo
stream. Offline tools also accept single-camera and paired image folders.

## Development

- Use Python 3.12+ and the locked environment: `uv sync --group dev`.
- Run Python checks with `uv run pytest`; frontend checks with
  `node --test tests/*.mjs`. No frontend build is required.
- Lint changed Python files with `uv run ruff check <paths>`.
- Start the app with `uv run stereo-calibrate gui`; inspect its CLI with `--help`.
  Prefer `gui --replay <session> --no-browser --port <unused-port>` for smoke tests
  so an existing camera owner is not interrupted.
- Make focused checkpoint commits after a coherent change and its relevant
  checks. Inspect the staged diff first; include validation in the commit message
  when useful. Do not push unless requested. Preserve unrelated uncommitted work.
- Keep large recorded sessions, generated outputs, environments, and credentials
  out of commits. Small intentional regression fixtures and the canonical board
  PDF/manifest belong in version control.

## Module boundaries

- `config.py` and `boards.py`: board identity, physical units, printable targets.
- `detection.py`, `observations.py`: image evidence and IDs.
- `lenses.py`, `poses.py`, `opencv.py`: model-specific math, pose and OpenCV compatibility.
- `intrinsics.py`, `calibration.py`, `artifacts.py`, `offline.py`: shared fitting,
  serialization, and image-folder workflows. Legacy scripts delegate to these.
- `validation.py`, `verification.py`, `readiness.py`, `physical.py`: independent checks, final
  verification policy, and physical diagnostics.
- `session.py`: atomic persistence, capture roles, immutable candidate history.
- `controller.py` and `workspace.py`: workflow and camera/session ownership.
- `devices.py`: read-only V4L2 discovery; never start streams to populate a menu.
- `schemas.py`, `web.py`, `static/`: HTTP contracts and presentation. Keep numerical
  calibration logic out of routes and JavaScript.

## Calibration invariants

- Use the board object's OpenCV geometry; never rebuild marker coordinates by
  hand. Board identity includes dictionary, rows/columns, legacy layout, IDs,
  and physical square/marker lengths. New default: packaged A4 7x5, 38/30 mm,
  `DICT_APRILTAG_25h9`, modern layout. Saved sessions keep their original board.
- Lengths and exported translations are millimetres. Extrinsics map
  `X_right = R * X_left + T`; they are not robot/world poses.
- Carry the explicit lens model through fitting, projection, validation,
  rectification, and export. Never infer an external model from coefficient count.
- Use original sensor pixels for calibration and validation. Resizing/cropping
  previews must not change observations, saved originals, or calibration matrices.
- Partial boards, including rod occlusion, are valid when enough non-collinear
  shared corners remain. Do not invent hidden corners, require a complete board,
  discard reliable points to equalize counts, or claim unseen image areas passed.
- Filter training outliers only. Keep failed validation observations in reports.
  Every new final candidate requires fresh verification in all nine guided regions
  and on the work surface where it was trained;
  older checks are regression evidence. Pixel RMS is not physical depth accuracy.
- Preserve existing data and immutable old candidate results. Runtime uses version 3;
  upgrade older sessions explicitly with a complete backup and a new fit. Never
  reinterpret an old candidate as having passed the current verification policy.

## Validation and performance

Use synthetic known geometry for model/transform changes, recorded fixtures for
detector changes, and lifecycle tests for UI/workspace changes. Cover both pinhole
and fisheye, partial and unequal corner sets, malformed input, and mismatched models.
Benchmark optimization on the same images/settings and report median/tail latency
alongside retained IDs and residual changes. Do not trade accuracy for FPS silently.
Document hardware-dependent limits when live capture or independent measurements
have not been tested.

Follow current official OpenCV documentation for numerical API changes. Keep the
tested OpenCV version pinned and update its lockfile with dependency changes.
See `docs/design.md` for architecture and research decisions.

This root file uses OpenAI's standard `AGENTS.md` convention:
https://learn.chatgpt.com/docs/agent-configuration/agents-md
Keep instructions concise and project-specific; narrower subdirectory guidance may
be added only when that directory needs different rules.
