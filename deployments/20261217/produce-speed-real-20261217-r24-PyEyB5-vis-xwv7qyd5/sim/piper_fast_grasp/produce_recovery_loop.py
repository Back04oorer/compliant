"""Offline supervisory loop. The PPO owns within-item recovery decisions."""

from dataclasses import replace

import numpy as np

from .produce_once import Lock
from .produce_pick_loop import isolated
from .produce_recovery import Policy, Recovery, load, supported
from .produce_vision import Tracker


from scripts.produce_efficiency.planar import usable

class FreshView:
    """Only accept three recent, stable FP frames from one stationary view."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tracker = Tracker(None)
        self.ids = {}
        self.latest = None

    def update(self, view, stamp, now):
        self.latest = None
        names = set(view.labels)
        if (
            not names
            or stamp <= self.tracker.stamp
            or not 0 <= now - stamp <= 0.2
            or any(
                "EDGE" in text or not usable(view,n,text) for n,text in view.labels.items()
            )
        ):
            self.reset()
            return
        ids = {n: view.count[n] for n in names}
        if ids != self.ids:
            self.reset()
            self.ids = ids
        t = self.tracker
        t.accept(
            stamp,
            {n: (uid, view.poses.get(n)) for n, (uid, _) in t.request().items()},
            now - stamp,
        )
        if not names.issubset(t.ready(now)) or any(t.tracks[n].hits < 3 for n in names):
            return
        locks = []
        for n in sorted(names):
            tr = t.tracks[n]
            lock = Lock.camera(
                n,
                replace(tr, uid=f"{n}-{ids[n]}", pose=tr.pose.copy()),
                view.models.support[n],
            )
            if not supported(*Recovery.xy_yaw(lock)) or not np.isfinite(lock.dz):
                return
            locks.append(lock)
        self.latest = isolated(locks)

    def lock(self, name):
        if self.latest is not None and self.latest.name == name:
            return self.latest
        return None


class Session:
    """One G while supplied, manual restart after empty or fault."""

    def __init__(self, vision):
        self.actor = Recovery.trained()
        self.vision = vision
        self.actor.trim = load("trim.npz")["trim"]
        self.edge = load("range.npz")["edge"]
        self.weights = load()
        self.auto = False
        self.busy = False
        self.after = -np.inf
        self.cycles = 0

    def start(self, lock, now, go=False):
        if self.busy:
            return False
        if (
            lock is None
            or not self.after < lock.track.stamp
            or not 0 <= now - lock.track.stamp <= 0.2
            or lock.track.hits < 3
            or lock.track.misses
            or not supported(*Recovery.xy_yaw(lock))
            or not np.isfinite(lock.dz)
        ):
            self.auto = False
            return False
        if not (go or self.auto):
            return False
        self.actor.configure(self.edge, Policy(self.weights), self.vision)
        self.busy = self.auto = True
        return True

    def completed(self, stamp):
        if not self.busy:
            raise RuntimeError("no current pick")
        self.busy = False
        self.after = stamp
        self.vision.reset()
        if self.actor.status == "swing":
            self.cycles += 1
        else:
            self.auto = False
