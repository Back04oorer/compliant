"""Compare two diagnostic recordings of the same static board, e.g. MJPEG versus YUYV.

Both recordings must use the same frozen candidate. Every frame with enough shared corners is
measured against that frozen model; nothing is fitted, filtered or credited. Frames from one
hold are correlated repeated measurements, not independent poses.
"""

import json
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .config import BoardConfig
from .observations import Observation
from .validation import view_metrics

MIN_SHARED = 12
MIN_TEMPORAL_FRAMES = 5
# Same tolerance as the guided position circle: 10% of the shorter image side.
POSITION_TOLERANCE = 0.1
SCALE_TOLERANCE = 0.1


def read_recording(directory):
    path = Path(directory) / "readings.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or rows[0].get("type") != "metadata":
        raise ValueError(f"{path} does not start with recording metadata.")
    return rows[0], [row for row in rows[1:] if row.get("type") == "frame"]


def _observation(row, size):
    points = (row.get("inspection") or {}).get("points") or {}
    eyes = []
    for eye in ("left", "right"):
        items = sorted((int(p["id"]), p["raw"]) for p in points.get(eye) or [])
        eyes += [np.array([i for i, _ in items], dtype=np.int64),
                 np.array([p for _, p in items], dtype=np.float64).reshape(-1, 2)]
    return Observation(str(row["frame_id"]), tuple(size), *eyes)


def _median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def summarize_recording(directory):
    metadata, frames = read_recording(directory)
    model = Calibration.from_dict(metadata["model"])
    board = BoardConfig(**metadata["board"])
    camera = metadata.get("camera") or {}
    metrics, centres, spreads, positions, errors = [], [], [], {"left": {}, "right": {}}, []
    for row in frames:
        observation = _observation(row, model.image_size)
        ids = observation.common()[0]
        if len(ids) < MIN_SHARED:
            continue
        try:
            metric = view_metrics(observation, model, board)
        except ValueError as error:
            errors.append(str(error))
            continue
        metrics.append(metric)
        centres.append(observation.left_points.mean(axis=0))
        spreads.append(float(np.sqrt(np.mean(np.sum(
            (observation.left_points - centres[-1]) ** 2, axis=1)))))
        for eye in ("left", "right"):
            for i, p in zip(getattr(observation, f"{eye}_ids"), getattr(observation, f"{eye}_points")):
                positions[eye].setdefault(int(i), []).append(p)
    temporal = {}
    for eye, values in positions.items():
        spread = [float(np.sqrt(np.mean(np.sum((np.array(v) - np.mean(v, axis=0)) ** 2, axis=1))))
                  for v in values.values() if len(v) >= MIN_TEMPORAL_FRAMES]
        temporal[eye] = _median(spread)
    motion = np.linalg.norm(np.diff(np.array(centres), axis=0), axis=1) if len(centres) > 1 else []

    def field(name):
        return _median([m[name] for m in metrics])

    return {
        "recording": str(Path(directory)),
        "candidate": metadata.get("candidate"),
        "pixel_format": camera.get("pixel_format", "MJPG"),
        "source": metadata.get("source"),
        "image_size": list(model.image_size),
        "frames": len(frames),
        "measured_frames": len(metrics),
        "measurement_errors": len(errors),
        "left_reprojection_rms_px": field("left_reprojection_rms_px"),
        "right_reprojection_rms_px": field("right_reprojection_rms_px"),
        "left_to_right_rms_px": field("left_to_right_rms_px"),
        "right_to_left_rms_px": field("right_to_left_rms_px"),
        "rectified_median_px": field("median_px"),
        "rectified_p95_px": field("p95_px"),
        "angular_median_px": _median([m["rectified"]["angular"]["median_px"] for m in metrics]),
        "temporal_rms_px": temporal,
        "median_frame_motion_px": _median(list(motion)),
        "left_centre_px": np.median(centres, axis=0).tolist() if centres else None,
        "left_spread_px": _median(spreads),
        "passes": sum(m["passed"] for m in metrics),
    }


def compare_recordings(first, second):
    a, b = summarize_recording(first), summarize_recording(second)
    if a["candidate"] != b["candidate"]:
        raise ValueError("Recordings use different frozen candidates; their residuals are not comparable.")
    if not a["measured_frames"] or not b["measured_frames"]:
        raise ValueError(f"Each recording needs frames with at least {MIN_SHARED} shared corners.")
    size = min(a["image_size"])
    offset = float(np.linalg.norm(np.subtract(a["left_centre_px"], b["left_centre_px"])))
    scale = b["left_spread_px"] / a["left_spread_px"]
    same_pose = offset <= POSITION_TOLERANCE * size and abs(scale - 1) <= SCALE_TOLERANCE
    changes = {}
    for key in ("left_reprojection_rms_px", "right_reprojection_rms_px", "left_to_right_rms_px",
                "right_to_left_rms_px", "rectified_median_px", "angular_median_px"):
        if a[key] and b[key] is not None:
            changes[key] = {"first": a[key], "second": b[key],
                            "relative_change": b[key] / a[key] - 1}
    return {
        "first": a,
        "second": b,
        "same_pose": same_pose,
        "left_centre_offset_px": offset,
        "left_spread_ratio": scale,
        "changes": changes,
        "scope": ("Frozen-model measurements of correlated frames from two holds; not training, "
                  "verification credit or a significance test. Compare only the same supported "
                  "pose. Lower per-eye reprojection RMS at an unchanged pose indicates less "
                  "image-measurement noise."),
    }
