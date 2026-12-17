"""Continuous picking until an empty scene or pause. Only new stationary observations can start a pick."""

from dataclasses import replace

import numpy as np

from .produce_layout import rectangles, separate
from .produce_once import Lock
from .produce_speed_real import supported
from .produce_vision import Tracker

# Low part of the reverse sweep, additional +Y beyond the static
# footprint. A long banana can sweep into the next prop before it lifts.
RESERVE = {"banana": 0.075, "carrot": 0.030, "lemon": 0.007}


def y_bounds(box):
    center, axes, extent = box
    dy = extent @ abs(axes[:, 1])
    return center[1] - dy, center[1] + dy


def isolated(locks):
    """Start at the tray side. Require room for the fingers and reverse sweep."""
    current = min(locks, key=lambda obj: obj.track.pose[1, 3])
    body, jaw = rectangles(current.name, *pose_xy(current))
    back = max(y_bounds(body)[1], y_bounds(jaw)[1]) + RESERVE[current.name]
    for other in locks:
        if other is current:
            continue
        box = rectangles(other.name, *pose_xy(other))[0]
        if (
            not separate(body, box)
            or not separate(jaw, box)
            or y_bounds(box)[0] - back < 0.009
        ):
            return None
    return current


def pose_xy(lock):
    xyz, yaw = lock.track.xyza()
    return xyz[:2], yaw


class PickLoop:
    """All transitions run on the UI thread. The worker receives one immutable lock."""

    def __init__(self):
        self.auto = False
        self.busy = False
        self.held_at = -np.inf
        self.last = None
        self.retry = False
        self.cycles = 0
        self.status = "PAUSED"
        self.reset_observations()

    def reset_observations(self):
        self.tracker = Tracker(None)
        self.candidate = None
        self.ids = {}
        self.stable = 0

    def pause(self, reason):
        self.auto = False
        self.candidate = None
        self.status = "PAUSED | " + reason

    def completed(self, result, held_at):
        # Called only after the bridge has confirmed the MIT hold. Stop or
        # control faults exit the session, never enter the retry path.
        if not self.busy or result["outcome"] not in ("swing", "miss"):
            raise RuntimeError("无有效保持结果")
        self.busy = False
        self.held_at = held_at
        self.reset_observations()
        self.status = "CHECKING HOLD"
        self.outcome = result["outcome"]
        if self.outcome == "miss" and self.retry:
            self.pause("RETRY LIMIT")
        if self.outcome == "swing":
            self.cycles += 1

    def same_pick(self, lock):
        if not self.auto or self.last is None or self.last.name != lock.name:
            return False
        # An explicit miss may push a prop far enough to get a new FP ID.
        # A successful stroke does not spend a future object's retry budget.
        return self.outcome == "miss" or self.last.track.uid == lock.track.uid

    def observe(self, view, stamp, now, stationary):
        self.candidate = None
        if self.busy:
            return
        if (
            not self.held_at < stamp
            or not 0 <= now - stamp <= 0.20
            or stamp <= self.tracker.stamp
        ):
            self.reset_observations()
            self.pause("WAIT FRESH FRAME")
            return
        names = frozenset(view.labels)
        if self.auto and now - self.held_at > 1.5:
            self.pause("REACQUIRE TIMEOUT")
        if not names:
            self.reset_observations()
            self.pause("EMPTY | refill then G")
            if not stationary:
                self.status = "WAIT FOR HOLD | KEEP CLEAR"
            return
        if not stationary:
            self.reset_observations()
            self.status = "WAIT FOR HOLD | KEEP CLEAR"
            return
        ids = {name: view.count[name] for name in names}
        if ids != self.ids:
            self.reset_observations()
            self.ids = ids
        t = self.tracker
        t.accept(
            stamp,
            {n: (uid, view.poses.get(n)) for n, (uid, _) in t.request().items()},
            now - stamp,
        )
        prefix = "AUTO" if self.auto else "PAUSED"
        if any("EDGE" in label for label in view.labels.values()):
            self.pause("EDGE | CHECK LAYOUT")
            return
        if not names.issubset(t.ready(now)) or any(
            "FP 3D" not in label for label in view.labels.values()
        ):
            self.stable = 0
            self.status = prefix + " | WAIT STABLE FP 3D"
            return
        locks = []
        for name in sorted(names):
            track = replace(
                t.tracks[name],
                uid=f"{name}-{ids[name]}",
                pose=t.tracks[name].pose.copy(),
            )
            lock = Lock.camera(name, track, view.models.support[name])
            if not supported(lock):
                self.pause("CHECK 20 x 30 cm / YAW")
                return
            locks.append(lock)
        self.stable += 1
        if self.stable < 2:
            self.status = prefix + " | CONFIRMING"
            return
        lock = isolated(locks)
        if lock is None:
            self.pause("SPACE PROPS APART")
            return
        if self.same_pick(lock) and self.retry:
            self.pause("RETRY LIMIT | CHECK PROP")
            return
        self.candidate = lock
        action = "RETRY" if self.same_pick(lock) else "NEXT"
        label = action if self.auto else "READY | G: start loop"
        self.status = f"{label} | {lock.track.uid}"

    def take(self, go, now):
        lock = self.candidate
        if self.busy or lock is None or not (go or self.auto):
            return None
        if not 0 <= now - lock.track.stamp <= 0.20:
            self.pause("FRAME EXPIRED")
            return None
        self.retry = self.same_pick(lock)
        self.last = lock
        self.auto = True
        self.busy = True
        self.candidate = None
        return lock, self.retry
