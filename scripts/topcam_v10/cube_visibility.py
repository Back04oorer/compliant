"""Depth evidence for the 40 mm cube during J tracking, after registration."""
import numpy as np

MAX_TABLE_HOLD = .50  # wall time since the last measured pose, including camera latency


def patch(center, depth, K):
    """Central footprint of the cube in aligned color / depth coordinates."""
    if not np.isfinite(center).all() or center[2] <= .05:
        return None
    pixel = K @ center
    u, v = np.rint(pixel[:2] / pixel[2]).astype(int)
    # A 24 mm square fits inside the projected central region at TopCam distances.
    r = int(np.clip(.012 * min(K[0, 0], K[1, 1]) / center[2], 6, 30))
    if not (r <= u < depth.shape[1]-r and r <= v < depth.shape[0]-r):
        return None
    return depth[v-r:v+r+1, u-r:u+r+1]


def surrounding_support(center, depth, K):
    """Recover a partially hidden center only with distributed visible surface returns."""
    roi = patch(center, depth, K)
    if roi is None:
        return False
    # Same depth band as the original 9x9 check, with support on multiple sides.
    z = center[2]
    good = (roi > z-.043) & (roi < z-.005)
    r = len(roi)//2
    quarters = (good[:r, :r], good[:r, -r:], good[-r:, :r], good[-r:, -r:])
    return good.mean() >= .35 and sum(q.mean() >= .25 for q in quarters) >= 3


def gripper_occlusion(previous, tip, base_from_camera, depth, K):
    """Require both synchronized jaw proximity and foreground at the last cube."""
    if tip is None or not np.isfinite(tip).all():
        return False
    delta = tip - previous[:3]
    if np.linalg.norm(delta[:2]) > .065 or not -.016 <= delta[2] <= .125:
        return False
    center = base_from_camera[:3, :3].T @ (previous[:3] - base_from_camera[:3, 3])
    roi = patch(center, depth, K)
    if roi is None:
        return False
    valid = np.isfinite(roi) & (roi > .05)
    # Missing depth alone cannot distinguish a disconnected camera from occlusion.
    foreground = valid & (roi < center[2]-.043)
    if foreground.mean() < .20 or (foreground | ~valid).mean() < .45:
        return False
    # Reject a frame-wide dropout or obstruction, even if the arm is nearby.
    scene = depth[::10, ::10]
    return np.mean(np.isfinite(scene) & (scene >= center[2]-.043)) >= .05
