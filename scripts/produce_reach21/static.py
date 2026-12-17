"""Numerical pose feasibility only. No joint targets are exported to any policy."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.produce_side.bench import SHAPE, scene
from sim.piper_fast_grasp.produce_side import Side

from .survey import OUT, X, Y

ANG = np.linspace(-np.pi / 2, np.pi / 2, 12, endpoint=False)
Z = [0.03, 0.09]


def setup():
    global t, m, d, limits, pairs, J, bid, offset
    t = scene("banana", SHAPE["banana"][0])
    m, d = t.m, t.d
    limits = Side().limits.copy()
    for j, k in enumerate(("banana", "carrot", "lemon")):
        d.joint(k + "_free").qpos[:3] = [2 + j, 3, -2]
    d.qpos[t.fingers] = [0.038, -0.038]
    bid = m.site_bodyid[t.tip]
    offset = m.site_pos[t.tip]
    assert np.allclose(m.site_quat[t.tip], [1, 0, 0, 0])
    J = np.empty((6, m.nv))
    pairs = []
    for i, j in combinations(sorted(t.robot), 2):
        a, b = m.body_weldid[m.geom_bodyid[[i, j]]]
        # Adjacent links and wrist housings share convex hulls in this model.
        chain = [b]
        for _ in range(2):
            chain.append(m.body_weldid[m.body_parentid[chain[-1]]])
        if a not in chain and a != b:
            pairs.append((i, j))


def clear():
    mj.mj_forward(m, d)
    if t.contacts("banana")[1]:
        return False
    for i, j in pairs:
        v = d.geom_xpos[i] - d.geom_xpos[j]
        if (
            v @ v < (m.geom_rbound[i] + m.geom_rbound[j]) ** 2
            and mj.mj_geomDistance(m, d, i, j, 0.002, None) <= 0
        ):
            return False
    return True


def solve(goal, angle, start):
    target = Rotation.from_euler("ZY", [angle, np.pi]).as_matrix()
    q = start.copy()
    low, high = limits
    reg = np.eye(6) * 0.012**2
    for _ in range(52):
        d.qpos[t.pos] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        R = d.xmat[bid].reshape(3, 3)
        p = d.xpos[bid] + R @ offset
        dp = goal - p
        dr = Rotation.from_matrix(target @ R.T).as_rotvec()
        if dp @ dp <= 0.002**2 and dr @ dr <= np.deg2rad(3) ** 2:
            if clear():
                return q
            return None
        mj.mj_jac(m, d, J[:3], J[3:], p, bid)
        A = J[:, t.vel]
        A[3:] *= 0.18
        err = np.concatenate((dp, 0.18 * dr))
        free = np.ones(7, dtype=bool)
        for _ in range(4):
            dq = A.T @ np.linalg.solve(A @ A.T + reg, err)
            saturated = ((q <= low + 1e-6) & (dq < 0)) | ((q >= high - 1e-6) & (dq > 0))
            if not np.any(saturated & free):
                break
            free[saturated] = False
            A[:, saturated] = 0.0
        if max(abs(dq)) < 1e-6:
            break
        q = np.clip(q + dq * min(1.0, 0.30 / max(abs(dq))), low, high)
    return None


def point(job):
    x, y, angle = job
    bearing = np.arctan2(-y, -x)
    q0 = t.home.copy()
    q0[0] += bearing - 0.36
    opt = [angle + (k * np.pi) for k in (-1, 0, 1)]
    opt = sorted(opt, key=lambda a: abs(a - bearing))[:2]
    lo, hi = limits
    results = []
    for a in opt:
        for side in [0.0, 0.85, -0.85]:
            q = q0.copy()
            q[6] += a - bearing
            q[2] += side
            q[4] -= side
            q = np.clip(q, lo, hi)
            grip = solve(np.array([x, y, Z[0]]), a, q)
            if grip is None:
                continue
            approach = solve(np.array([x, y, Z[1]]), a, grip)
            if approach is not None:
                reserve = float(
                    np.min(np.minimum([grip, approach] - lo, hi - [grip, approach]))
                )
                return True, True, reserve
            results.append(grip)
    return bool(results), False, -1.0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        7, mp_context=mp.get_context("spawn"), initializer=setup
    ) as ex:
        rows = list(ex.map(point, product(X, Y, ANG), chunksize=6))
    grip, above, reserve = [
        np.array(v).reshape(len(X), len(Y), len(ANG)) for v in zip(*rows, strict=True)
    ]
    np.savez(
        OUT / "static.npz",
        x=X,
        y=Y,
        angle=ANG,
        z=Z,
        grip=grip,
        both=above,
        reserve=reserve,
    )
    print(grip.sum(), above.sum(), grip.size)
    print(above.sum(axis=2))
