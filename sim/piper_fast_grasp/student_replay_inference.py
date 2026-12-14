"""Replay recorded FoundationPose frames with one saved robot state. Outputs normalized actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .foundation_pose import CUBE_SYMMETRIES, policy_pose
from .gpu_policy import load_actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    poses = json.loads(args.poses.read_text())
    state = json.loads(args.state.read_text())
    calibration = json.loads(args.calibration.read_text())
    if (poses["camera_serial"] != calibration["camera"]["serial"]
            or poses["robot_frame"] != calibration["robot_frame"]
            or poses["translation_unit"] != "m"):
        raise ValueError("Camera, base frame or distance unit mismatch")
    base_from_camera = np.asarray(calibration["T_base_camera"])
    fields = (("q_rad", 7), ("qd_rad_s", 7), ("finger_q_m", 2), ("finger_force_N", 2))
    parts = []
    for name, length in fields:
        values = np.asarray(state[name], dtype=np.float32)
        if values.shape != (length,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name}")
        parts.append(values)
    actor = load_actor(args.checkpoint).eval()
    previous = None
    results = []
    for frame in poses["frames"]:
        pose = policy_pose(np.asarray(frame["T_camera_object"]), base_from_camera, previous, CUBE_SYMMETRIES)
        previous = pose[3:].copy()
        obs = np.concatenate([pose, *parts])
        action, _ = actor.predict(obs)
        if action.shape != (5,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Invalid student output")
        results.append(dict(frame=frame["frame"], observation=obs.tolist(), action=action.tolist()))
    if not results:
        raise ValueError("No recorded poses")
    print(json.dumps(dict(checkpoint=str(args.checkpoint), state=state, frames=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
