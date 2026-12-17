"""Isolated feed cell. RUN is the only entry into automatic operation."""

import numpy as np


class Supply:
    """Mixin for ProbeSession. It does not generate any joint or jaw targets."""

    waiting_clear = False
    last_frame = -np.inf

    def arm_run(self, now):
        if self.busy or self.reason != "START" or self.auto:
            raise RuntimeError("需要新的 RUN 会话")
        self.after = now
        self.frames.reset()
        self.reason = "RUN"
        self.auto = True

    def completed(self, stamp):
        running = self.auto
        super().completed(stamp)
        if running and self.actor.status == "no_target":
            # A failed reacquisition must not start an unbounded retry of the
            # same object. Require an actual empty observation after the hold.
            self.waiting_clear = True
            self.auto = True
        if not running:
            self.pause("USER")

    def observe(self, view, stamp, now, state):
        if self.busy or not self.auto:
            return None
        valid = max(self.after, self.last_frame) < stamp and 0 <= now - stamp <= 0.20
        if not valid or stamp - self.last_frame > 0.20:
            self.frames.reset()
            self.quiet = 0
        if not valid:
            self.blocker = "等待新画面"
            return None
        self.last_frame = stamp
        if max(map(abs, state.qd)) > 0.1:
            self.quiet = 0
        elif state.joint_stamp > self.last_sample:
            self.quiet += 1
        self.last_sample = state.joint_stamp
        if self.quiet < 2:
            self.frames.reset()
            self.blocker = "等待机械臂停稳"
            return None
        if not view.labels:
            self.frames.reset()
            self.waiting_clear = False
            self.blocker = "空区等待 · 来料自动抓取 · 禁止伸手"
            return None
        if self.waiting_clear:
            self.blocker = "重抓目标已丢失，等待空区 · 禁止伸手"
            return None
        self.frames.update(view, stamp, now)
        lock = self.frames.latest
        self.blocker = "" if lock else self.describe(view, self.frames)
        return lock


def handle(loop, lock, now, key):
    if key in (ord("P"), ord("p")):
        loop.pause("USER")
        return False
    if not loop.auto or loop.busy or lock is None:
        return False
    if lock is not loop.frames.latest or not loop.start(lock, now):
        loop.pause("STALE")
        return False
    return True


def feedback_error(state, now):
    age = (now - state.stamp) * 1000
    joint = state.joint_stamp
    joint_age = "缺失" if joint is None else f"{(now - joint) * 1000:.1f}ms"
    return (
        f"右臂反馈无效、过期或未就绪：ready={state.ready}，反馈年龄 {age:.1f}ms，"
        f"关节年龄 {joint_age}，{getattr(state, 'mode_detail', '')}"
    )
