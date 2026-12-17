"""Offline scoring of the existing r22 PPO head with the r23 descent frozen."""

import json
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from scripts.produce_dive23 import bench as d
from scripts.produce_reach21.middle import middle

OUT = Path("outputs/produce_center24")
OUT.mkdir(exist_ok=True)
BASE = d.COAST[0]
DIVE = np.load(d.OUT / "r23.npz")["w"]
# Area weighting, not the oversampling of the narrow +Y strip used for stress tests.
GRID = np.array(
    [
        [x, y, 0.030]
        for x in np.arange(-0.545, -0.26, 0.01)
        for y in np.arange(-0.160, 0.185, 0.01)
        if middle([x, y], 0)
    ]
)
CENTER = GRID[:, :2].mean(0)


@lru_cache
def rays():
    from sim.piper_fast_grasp.produce_camera import calibration

    eye = calibration()[2][:3, 3].copy()
    vec = GRID - eye
    dist = np.linalg.norm(vec, axis=1)
    return eye, (vec / dist[:, None]).ravel(), dist


def blocked(t):
    eye, vec, limits = rays()
    ids = np.empty(len(limits), np.int32)
    dist = np.empty_like(limits)
    mj.mj_multiRay(t.m, t.d, eye, vec, None, False, -1, ids, dist, None, len(ids), 2.0)
    return np.mean(np.isin(ids, list(t.robot)) & (dist < limits))


def length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def gaps(t):
    """Audit the stopped gripper, including both fingers, against modeled surfaces."""
    hand = [
        t.m.geom(name).id for name in ("gripper_base", "gripper_link1", "gripper_link2")
    ]
    fixtures = np.flatnonzero(t.m.geom_bodyid == t.m.body("fixtures").id)

    def gap(objects):
        return min(
            mj.mj_geomDistance(t.m, t.d, g, int(o), 2.0, None)
            for g in hand
            for o in objects
        )

    return {
        "table_gap": gap([t.m.geom("grasp_table").id]),
        "mount_gap": gap([t.m.geom("base_link").id, *fixtures]),
    }


def trial(job):
    task, mat, action = job
    raw = d.BASE
    first = True

    def measure(args):
        nonlocal first
        r = raw((*args[:2], action if first else None))
        first = False
        a = d.b.s.smooth.actor
        t = a.plant.t
        p = np.asarray(a.tip_actual)
        phases = [k for k, _ in a.history]
        r["approach"] = None
        if "probe" in phases:
            j = 2 * phases.index("probe")
            if j < len(p):
                r["approach"] = length(p[: j + 1])
        m = r["post"]
        if m:
            mj.mj_forward(t.m, t.d)
            end = t.d.site_xpos[t.tip].copy()
            m.update(
                stop=end,
                travel=length(np.vstack([p[-122:], end])),
                offset=np.linalg.norm(end[:2] - CENTER),
                expected=np.linalg.norm(GRID - end, axis=1).mean(),
                blocked=blocked(t),
                **gaps(t),
            )
            for k in ("path", "vy", "speed"):
                del m[k]
        return r

    with patch.object(d, "BASE", measure):
        return d.run((task, DIVE, None, (mat, True)))


def pairs(n, seed, offset):
    first = d.b.prepare(d.b.sample(n, seed, offset))
    raw = d.b.sample(n, seed + 1, offset + 300000)
    other = d.b.prepare([(i, p, 1, *rest) for i, p, _, *rest in raw])
    np.random.default_rng(seed + 2).shuffle(other)
    return [[a, b] for a, b in zip(first, other, strict=True)]


def batch(ex, tasks, w, actions=None):
    if actions is None:
        actions = [None] * len(tasks)
    return list(ex.map(trial, ((t, w, z) for t, z in zip(tasks, actions, strict=True))))


def save(name, data):
    (OUT / name).write_text(
        json.dumps(data, default=lambda a: np.asarray(a).tolist(), allow_nan=False)
        + "\n"
    )
