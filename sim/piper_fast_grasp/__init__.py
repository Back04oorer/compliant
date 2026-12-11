"""NERO pose-based grasp training."""
POSE_CONFIG = {"robot": "nero_agx_gripper", "observation": "pose"}


def is_pose_config(config):
    return isinstance(config, dict) and all(config.get(key) == value for key, value in POSE_CONFIG.items())
