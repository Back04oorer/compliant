"""One continuous physics rollout per target, with noisy observations and clock jitter."""

from collections import deque

import numpy as np

from scripts.produce_side.bench import FINGERS, Bench, Z
from sim.piper_fast_grasp import produce_recovery as p
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_vision import Track

from .survey import arc, flight, snapshots


class Observations:
    """A simulated, noisy 3-D sensor. Only stable post-lift observations are public."""

    def reset(self):
        self.buf = deque(maxlen=3)
        self.frames = 0

    def sense(self, t, name):
        self.frames += 1
        if self.frames % 4:
            return
        body = t.d.body(name)
        xyz = body.xpos.copy()
        yaw = np.arctan2(body.xmat[3], body.xmat[0])
        if not 0.005 < xyz[2] < 0.075 or self.occluded:
            self.buf.clear()
            return
        xyz[:2] += self.rand.normal(0, 0.0007, 2) + self.bias[:2]
        xyz[2] = Z[name] + self.bias[2]
        yaw += self.rand.normal(0, 0.013) + self.bias[3]
        self.buf.append((xyz, yaw, t.d.time))

    def lock(self, name):
        if len(self.buf) != 3:
            return None
        xyz, yaw, stamp = self.buf[-1]
        if any(
            np.linalg.norm(q - xyz) > 0.005 or np.cos(yaw - a) < 0.995
            for q, a, _ in self.buf
        ):
            return None
        T = np.eye(4)
        T[:3, 3] = xyz
        T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        return Lock(name, Track(name, T, stamp, 3))


def init():
    global b, starts, vision, edge
    b = Bench()
    b.a = p.Recovery.trained()
    starts = snapshots()
    edge = p.load("range.npz")["edge"]
    vision = Observations()


def situation(seed, mode, center):
    rng = np.random.default_rng(seed)
    x, y = center + rng.uniform(-0.15, 0.15, 2)
    yaw = rng.uniform(-0.40, 0.40) + rng.integers(2) * np.pi
    displacement = np.zeros(2)
    if mode in ("moved", "absent", "shift", "blocked", "double"):
        y = rng.uniform(-0.145, 0.115)
        x = rng.uniform(center[0] - 0.123, center[0] + 0.123)
        yaw = rng.uniform(-0.275, 0.275) + rng.integers(2) * np.pi
        d = {
            "moved": (0.083, 0.110),
            "absent": (0.083, 0.110),
            "shift": (0.026, 0.052),
            "blocked": (0.012, 0.026),
            "double": (0.083, 0.100),
        }[mode]
        displacement = rng.uniform(*d) * np.array([-np.sin(yaw), np.cos(yaw)])
        if displacement[1] * (y - center[1]) > 0:
            displacement *= -1.0
    return [x, y, yaw], displacement


def run(seed, mode, policy, strength=0.0, center=p.CENTER, pose=None, show=None):
    a = b.a
    name = p.NAMES[seed % 3]
    q, w, dt, transfer = starts[seed % len(starts)]
    xyz, displacement = situation(seed, mode, center)
    if pose is not None:
        xyz = pose
    vision.rand = np.random.default_rng(seed + 1123)
    vision.bias = (
        vision.rand.uniform(-1.0, 1.0, 4)
        * [0.002, 0.002, 0.001, 0.035]
        * (0.4 + strength)
    )
    vision.occluded = mode == "absent"
    a.configure(edge, policy, vision, center)
    samples = []

    def sense(t, phase, row):
        a.effort = float(t.d.actuator_force[7])
        if phase == "observe":
            if mode == "double":
                vision.bias[:2] = -0.85 * displacement if not a.fresh else 0.0
            vision.sense(t, name)
        if phase in ("close", "reopen"):
            contact = t.contacts(name)[0] & FINGERS
            samples.append((a.ticks, len(contact), t.d.body(name).xipos[2]))
        if show is not None:
            show(t, phase, row, a)

    r = b.run(
        name,
        seed,
        strength,
        pose=xyz,
        initial=(q, w),
        from_hold=transfer,
        capture=sense,
        intervals=dt if not strength else None,
        measure=True,
        displacement=displacement,
        horizon=1100,
    )
    r.update(
        mode=mode,
        status=a.status,
        commands=[p.LABELS[row[2]] for row in policy.trace],
        stamps=list(a.tick_decisions),
        fresh=a.fresh,
        observed=xyz,
        delta=displacement.tolist(),
        good=bool(flight(r)),
        arc=bool(arc(r)),
    )
    return r, samples
