"""RUN capture stays on the GUI thread. A single worker owns FP inference."""

from time import monotonic


class Tracking:
    """At most one unconsumed inference and no queued camera frames.

    The control loop reads the timestamp of the last *acquired* RGB-D frame.
    Tracking, initial locks and re-locks use the source stamp of each result.
    Only this consumer submits work, after consumption of the previous view.
    """

    def __init__(self, view, executor):
        self.view = view
        self.worker = executor
        self.pending = None
        self.previous = None
        self.delayed = 0
        self.overlay = None

    def poll(self, loop, task, rgb, depth, stamp, read):
        request = loop.vision.request if task is not None else None
        lock = None
        image = rgb
        marks = ()
        if self.pending is not None:
            future, owner, token, frame, when = self.pending
            if not future.done():
                # An unfinished inference is not a missed detection. Keep only
                # a short-lived outline on the latest image, never a lock.
                if self.overlay is not None:
                    previous_task, previous_req, source, outline = self.overlay
                    if (
                        previous_task is task
                        and previous_req is request
                        and 0 <= stamp - source <= 0.10
                        and monotonic() - source <= 0.10
                    ):
                        return image, outline, None
                return image, marks, lock
            self.pending = None
            self.overlay = None
            detected, _ = future.result()
            if owner is task and token is request:
                now = monotonic()
                if not 0 <= now - when <= 0.20:
                    self.delayed += 1
                    print(
                        f"丢弃过期定位，帧龄 {(now - when) * 1000:.1f} ms，等待新观测",
                        flush=True,
                    )
                    if request is not None:
                        request.candidate = None
                        request.frames.reset()
                    else:
                        loop.frames.reset()
                        loop.quiet = 0
                        loop.blocker = "等待新的稳定定位"
                else:
                    image, marks = frame, detected
                    if detected and all(
                        isinstance(m, tuple) and len(m) == 4 for m in detected
                    ):
                        outline = tuple(
                            (
                                box,
                                None,
                                label.split("  ", 1)[0] + "  ...",
                                (160, 160, 160),
                            )
                            for box, _, label, _ in detected
                        )
                        self.overlay = task, request, when, outline
                    if request is not None:
                        if self.previous is not None and when - self.previous > 0.20:
                            request.candidate = None
                            request.frames.reset()
                        request.update(self.view, when, now)
                    elif task is None:
                        state = loop.actor.read_checked(read)
                        lock = loop.observe(self.view, when, monotonic(), state)
                    self.previous = when
        if lock is None and (
            task is None
            or (request is not None and not request.invalid and stamp > request.after)
        ):
            future = self.worker.submit(self.view.track, rgb, depth, stamp)
            self.pending = future, task, request, rgb, stamp
        elif task is not None and request is None and not marks and depth is not None:
            marks = tuple(
                self.view.foreground.overlay(self.view.count, rgb, depth, stamp)
            )
        return image, marks, lock


def verify_reply(reply, action_id, target, phase):
    if reply == "wait_for_pose":
        raise RuntimeError(f"第 {action_id} 步 {phase} 相机帧发送前过期，指令未发送")
    if (
        not isinstance(reply, dict)
        or reply.get("action_id") != action_id
        or reply.get("target") != target
    ):
        raise RuntimeError(f"第 {action_id} 步 {phase} 回执未匹配")
