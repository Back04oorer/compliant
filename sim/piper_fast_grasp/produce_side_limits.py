"""R6 limits shared by the policy and ROS bridge. No simulator imports."""

import numpy as np

# NERO User Manual, page 9. The actor also intersects these with its URDF.
SPEED = np.deg2rad([180.0, 180.0, 180.0, 225.0, 225.0, 225.0, 225.0])
MANUAL = np.deg2rad(
    [[-157, -15, -160, -60, -160, -43, -90], [157, 190, 160, 125, 160, 58, 90]]
)


def check_speed(qd, label):
    speeds = np.abs(qd)
    if speeds.shape != (7,) or not np.isfinite(speeds).all():
        raise ValueError(f"{label}速度无效")
    j = int(np.argmax(speeds / SPEED))
    if speeds[j] >= SPEED[j]:
        raise ValueError(
            f"{label} J{j + 1} 速度 {speeds[j]:.3f} rad/s 达到阈值 {SPEED[j]:.3f} rad/s"
        )


def check_position(q, label, limits=MANUAL):
    q = np.asarray(q)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError(f"{label}位置无效")
    outside = np.flatnonzero((q < limits[0]) | (q > limits[1]))
    if outside.size:
        j = outside[0]
        raise ValueError(f"{label} J{j + 1} 位置 {q[j]:.4f} rad 超出横抛范围")
