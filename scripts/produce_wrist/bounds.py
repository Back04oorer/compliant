"""Legion r11 deployment envelope, shared by initial and refreshed locks."""

import numpy as np

RADIUS = 0.55


def inside(xy, yaw, center, half):
    return bool(
        np.isfinite(yaw)
        and np.all(np.isfinite(xy))
        and np.all(abs(xy - center) <= half + 1.0e-8)
        and np.linalg.norm(xy) <= RADIUS + 1.0e-8
    )


def area(K, base, center, half):
    # Left boundary on the base plane is the intersection with a circle.
    y = np.linspace(center[1] - half[1], center[1] + half[1], 65)
    left = np.maximum(center[0] - half[0], -np.sqrt(RADIUS**2 - y**2))
    right = center[0] + half[0]
    xy = np.column_stack([np.r_[left, right, right], np.r_[y, y[-1], y[0]]])
    corners = np.column_stack((xy, np.full(len(xy), 0.002), np.ones(len(xy))))
    pix = K @ np.linalg.solve(base, corners.T)[:3]
    return np.rint((pix[:2] / pix[2]).T).astype(np.int32)


def clipped(mask):
    return any(
        np.any(edge) for edge in (mask[:2], mask[-2:], mask[:, :2], mask[:, -2:])
    )
