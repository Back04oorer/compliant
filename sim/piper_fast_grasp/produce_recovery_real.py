"""Measured r9 adapter. Camera updates never block the 100 Hz motor loop."""

from time import monotonic

import numpy as np

from .produce_arc65_real import LiveArc
from .produce_recovery import LABELS, PICK, Recovery, load
from .produce_recovery_loop import FreshView, Session


class Observation:
    def __init__(self):
        self.after = monotonic()
        self.frames = FreshView()
        self.candidate = None
        self.invalid = False

    def update(self, view, stamp, now):
        if self.invalid or stamp <= self.after:
            return
        if (
            not view.labels
            or not 0 <= now - stamp <= 0.20
            or any("EDGE" in text for text in view.labels.values())
        ):
            self.invalid = True
            self.candidate = None
            return
        self.candidate = None
        self.frames.update(view, stamp, now)
        self.candidate = self.frames.latest

    def get(self, name):
        lock = self.candidate
        if (
            self.invalid
            or lock is None
            or lock.name != name
            or not 0 <= monotonic() - lock.track.stamp <= 0.2
        ):
            return None
        return lock


class Reacquire:
    """Replace the whole request to discard late GPU results from prior picks."""

    def __init__(self):
        self.request = None

    def reset(self):
        self.request = Observation()

    def lock(self, name):
        req = self.request
        self.request = None
        return req.get(name) if req is not None else None


class LiveRecovery(Recovery, LiveArc):
    def read_checked(self, read):
        state = super().read_checked(read)
        if not np.isfinite(state.effort):
            raise ValueError("夹爪负载无效")
        self.effort = float(state.effort)
        self.sample_stamp = state.joint_stamp
        return state

    def next_target(self, state):
        self.ticks += 1
        if self.sample_stamp > self.previous_stamp:
            self.grip_history.append((state.width, self.effort))
            self.previous_stamp = self.sample_stamp
        return LiveArc.next_target(self, state)

    def motion_steps(self, name):
        # Keep the trained observation period, allowing more servo cycles for FP.
        observed = 0
        for row in super().motion_steps(name):
            if row[0] == "observe":
                observing = self.vision.request
                yield row
                observed += 1
                if observed < 17 and not observing.invalid:
                    continue
                observed = 0
                while (
                    not observing.invalid
                    and observing.get(name) is None
                    and monotonic() - observing.after < 1.2
                    and self.ticks < 900
                ):
                    yield row
                if observing.invalid or self.ticks >= 900:
                    self.stop("no_target")
                    return
            else:
                yield row

    def decide(self, name, view=None):
        choice = super().decide(name, view)
        if choice == PICK:
            self.current = view
        return choice

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        self.previous_stamp = -np.inf
        self.current = lock
        if self.ticks or lock.track.hits < 3:
            raise ValueError("需要稳定的新抓点")

        def logged(op, **kw):
            if op == "target":
                tr = self.current.track
                if (
                    self.tick_decisions
                    and self.tick_decisions[-1] == self.ticks
                    and self.policy.trace[-1][2] == PICK
                ) and not 0 <= monotonic() - tr.stamp <= 0.2:
                    raise RuntimeError("重抓姿态过期")
                kw.update(
                    pose_time=tr.stamp,
                    pose=tr.pose.tolist(),
                    uid=tr.uid,
                    mesh_dz=self.current.dz,
                    grip_effort=self.effort,
                    reacquisitions=len(self.fresh),
                    decision=LABELS[self.policy.trace[-1][2]]
                    if self.policy.trace
                    else "",
                )
            if (
                op == "hold"
                and kw.get("reason") == "随挥完成"
                and self.status != "swing"
            ):
                kw["reason"] = "r9 暂停 " + self.status
            return rpc(op, **kw)

        report = super().execute(lock, read, logged, frame_time, stop, pace=pace)
        if report is not None:
            report.update(
                reacquisitions=len(self.fresh),
                uid=self.current.track.uid,
                decisions=[LABELS[row[2]] for row in self.policy.trace],
            )
        return report


class LiveSession(Session):
    def __init__(self):
        self.vision = Reacquire()
        self.actor = LiveRecovery.trained()
        self.actor.trim = load("trim.npz")["trim"]
        self.edge = load("range.npz")["edge"]
        self.weights = load()
        self.actor.peak = 0.0
        self.auto = self.busy = False
        self.after = -np.inf
        self.cycles = 0
        self.frames = FreshView()
        self.last_uid = None
        self.quiet = 0
        self.last_sample = -np.inf
        self.reason = "G starts loop"

    def completed(self, stamp):
        super().completed(stamp)
        self.vision.request = None
        self.frames.reset()
        self.quiet = 0
        self.last_sample = -np.inf
        self.last_uid = self.actor.current.track.uid
        if self.actor.status != "swing":
            self.pause(self.actor.status)

    def pause(self, reason):
        self.auto = False
        self.reason = reason

    def observe(self, view, stamp, now, state):
        if not self.after < stamp or not 0 <= now - stamp <= 0.20:
            self.frames.reset()
            self.pause("STALE")
            return None
        if self.auto and now - self.after > 1.5:
            self.pause("TIMEOUT")
        if not view.labels:
            self.pause("EMPTY")
        if any("EDGE" in s for s in view.labels.values()):
            self.pause("EDGE")
        if max(map(abs, state.qd)) > 0.1:
            self.quiet = 0
        elif state.joint_stamp > self.last_sample:
            self.quiet += 1
        self.last_sample = state.joint_stamp
        if self.quiet < 2:
            self.frames.reset()
            return None
        self.frames.update(view, stamp, now)
        lock = self.frames.latest
        if lock is not None and self.auto and lock.track.uid == self.last_uid:
            self.pause("SAME ID AFTER THROW")
        return lock
