"""Hierarchical recovery PPO. No ROS, camera or robot entry point."""

from collections import deque

import numpy as np

from .produce_arc65 import LowArc
from .produce_range30 import OUT, Edge
from .produce_refeed import APPROACH, CLOSE_Z, WIDTH
from .produce_side import NAMES

PRESS, SWING, OPEN, LIFT, PICK, PAUSE = range(6)
LABELS = ("press", "swing", "open", "lift", "pick", "pause")
OBS = 22
CENTER = np.array([-0.41, -0.015])
HALF = np.array([0.15, 0.15])


def supported(xy, yaw, center=CENTER):
    return (
        np.all(np.isfinite(xy))
        and np.all(abs(xy - center) <= HALF + 1.0e-8)
        and abs((yaw + np.pi / 2) % np.pi - np.pi / 2) <= 0.4 + 1.0e-8
    )


class Policy:
    """Sampling and evaluation use the same unnormalized logits."""

    def __init__(self, weights, rng=None):
        self.weights = weights
        self.rng = rng
        self.trace = []

    def choose(self, x, mask):
        w = self.weights
        hidden = np.tanh(x @ w["w1"] + w["b1"])
        logits = hidden @ w["w2"] + w["b2"]
        logits = np.where(mask, logits, -1.0e8)
        dist = np.exp(logits - logits.max())
        dist /= dist.sum()
        a = int(self.rng.choice(len(LABELS), p=dist) if self.rng else dist.argmax())
        self.trace.append([x, mask, a, float(np.log(dist[a])), 0.0])
        return a


class Recovery(Edge, LowArc):
    """The decision network issues individual options, never a bundled retry."""

    def configure(self, edge, policy, vision, center=CENTER):
        self.edge = edge
        self.policy = policy
        self.vision = vision
        self.center = center
        self.ticks = 0
        self.status = "running"
        self.fresh = []
        self.effort = 0.0
        self.grip_history = deque(maxlen=6)
        self.timing = {}
        self.tick_decisions = []

    @property
    def tip_z(self):
        return float(self.d.site_xpos[self.tip, 2])

    @property
    def aperture(self):
        return float(-np.diff(self.d.qpos[self.fingers]).item())

    def next_target(self, state):
        self.ticks += 1
        self.grip_history.append((state.width, float(self.effort)))
        return super().next_target(state)

    def decide(self, name, view=None):
        widths, efforts = map(np.array, zip(*self.grip_history))
        lo, hi = WIDTH[name]
        pos = self.d.site_xpos[self.tip]
        w = self.aperture
        gap = self.width
        available = view is not None
        delta = (
            (view.track.pose[:2, 3] - self.locked[0][:2]) if available else np.zeros(2)
        )
        x = np.array(
            [
                *(float(name == fruit) for fruit in NAMES),
                (w - 0.04) / 0.024,
                (gap - 0.04) / 0.024,
                (w - gap) / 0.004,
                (widths[-1] - widths[0]) / 0.004,
                np.ptp(widths) / 0.002,
                (min(widths) - lo) / 0.006,
                (hi - max(widths)) / 0.006,
                efforts.mean(),
                efforts.max(),
                efforts.min(),
                (pos[2] - CLOSE_Z[name]) / 0.01,
                np.linalg.norm(pos[:2] - self.locked[0][:2]) / 0.025,
                np.max(abs(self.d.qvel[self.vel])),
                self.ticks / 350.0,
                float(available),
                delta[0] / 0.075,
                delta[1] / 0.075,
                np.linalg.norm(delta) / 0.035,
                float(w >= 0.066),
            ],
            dtype=np.float32,
        )
        # Physical option availability only. A rejected option stops the trial.
        mask = (
            np.array([False, False, False, False, True, True])
            if available
            else np.array([True, True, w < 0.070, w >= 0.066, False, True])
        )
        self.tick_decisions.append(self.ticks)
        return self.policy.choose(np.clip(x, -3.0, 3.0), mask)

    def release_permitted(self, name):
        # Independent last veto. It can only terminate, never pick a recovery.
        w, e = map(np.array, zip(*self.grip_history))
        lo, hi = WIDTH[name]
        return (
            len(w) == 6
            and lo <= w.min()
            and w.max() <= hi
            and np.ptp(w) < 0.00075
            and self.aperture - self.width > 0.0012
            and e.max() < -0.40
            and self.tip_z <= CLOSE_Z[name] + 0.001
        )

    def stop(self, why):
        self.status = why
        self.timing = {"outcome": "paused", "why": why}

    def motion_steps(self, name):
        while self.ticks < 900:
            gap = APPROACH[name]
            z = min(CLOSE_Z[name] + self.extra_z, CLOSE_Z[name] + 0.001)
            close = 0
            stream = LowArc.motion_steps(self, name)
            for phase, q, _ in stream:
                if phase == "close":
                    close += 1
                    if self.tip_z <= z:
                        gap = 0.018
                    if close == 28:
                        break
                yield phase, q, gap
            anchor = self.d.qpos[self.pos].copy()
            while self.ticks < 900:
                choice = self.decide(name)
                if choice == SWING:
                    if not self.release_permitted(name):
                        self.stop("veto")
                        return
                    before = self.aperture
                    yield "close", q, 0.018
                    yield from stream
                    if self.aperture - before < 0.006:
                        self.stop("release")
                        return
                    self.status = "swing"
                    self.timing.update(outcome="swing")
                    return
                if choice == PRESS:
                    # Do not push further down on a possible obstruction.
                    for _ in range(9):
                        yield "close", anchor, 0.018 if self.tip_z <= z else gap
                elif choice == OPEN:
                    for _ in range(75):
                        if self.aperture >= 0.071:
                            break
                        yield "reopen", anchor, 0.084
                elif choice == LIFT:
                    yield from self.reach_commands(name, "approach")
                    park = self.d.qpos[self.pos].copy()
                    for _ in range(36):
                        yield "settle", park, 0.084
                        if (
                            np.max(abs(self.d.qvel[self.vel])) < 0.09
                            and self.tip_z > 0.13
                        ):
                            break
                    else:
                        self.stop("not_settled")
                        return
                    # New independent view only after the fingers have cleared.
                    self.vision.reset()
                    for _ in range(17):
                        yield "observe", park, 0.084
                    lock = self.vision.lock(name)
                    if lock is None or not supported(*self.xy_yaw(lock), self.center):
                        self.stop("no_target")
                        return
                    if self.decide(name, lock) != PICK:
                        self.stop("pause")
                        return
                    self.fresh.append(lock.track.pose[:2, 3].tolist())
                    self.resume = park
                    # Install a fresh pose while keeping the ongoing motor stream.
                    active = self.steps
                    super().begin(lock, [*self.d.ctrl[:7], self.width])
                    self.steps = active
                    break
                else:
                    self.stop("pause")
                    return
        self.stop("expired")

    @staticmethod
    def xy_yaw(lock):
        xyz, yaw = lock.track.xyza()
        return xyz[:2], yaw


def load(name="policy.npz"):
    with np.load(OUT / name) as file:
        return dict(file)
