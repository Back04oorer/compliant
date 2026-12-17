"""Legion loop window. A new placement after an empty frame never starts motion."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

import cv2
import numpy as np

from .produce_pick_loop import PickLoop
from .produce_refeed import LiveRefeed
from .produce_speed_live import zone

WINDOW = "Legion | r8 ARC -Y | G starts LOOP | KEEP CLEAR"


def window(stream, view, actor, read, rpc):
    loop = PickLoop()
    stop = Event()
    task = None
    last_g = -np.inf
    actor.peak = 0.0
    quiet = 0
    last_joint = -np.inf

    def latest_frame():
        return stamp

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for rgb, depth, stamp in stream:
                if task is not None and task.done():
                    report = task.result()
                    if report is None:
                        return
                    loop.completed(report, actor.held_at)
                    print("MIT 保持已确认", report, flush=True)
                    task = None
                    quiet = 0
                    last_joint = -np.inf
                    last_g = monotonic()
                    # No poses collected during the stroke can arm a subsequent pick.
                    continue
                if task is not None:
                    marks = ()
                    status = "MOVING | " + (
                        "P: pause after pick" if loop.auto else "pausing after pick"
                    )
                else:
                    marks, _ = view.track(rgb, depth, stamp)
                    state = actor.read_checked(read)
                    if max(map(abs, state.qd)) > 0.1:
                        quiet = 0
                    elif state.joint_stamp > last_joint:
                        quiet += 1
                    last_joint = state.joint_stamp
                    loop.observe(view, stamp, monotonic(), quiet >= 2)
                    status = loop.status
                    if quiet < 2:
                        status = "WAIT FOR HOLD | KEEP CLEAR"
                image = view.draw(
                    rgb, marks, f"r8 | throws {loop.cycles} | " + status + " | S: stop"
                )
                cv2.imshow(WINDOW, image)
                key = cv2.waitKey(1) & 255
                if (
                    key in (27, ord("q"), ord("Q"), ord("s"), ord("S"))
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    stop.set()
                    if task is not None:
                        task.result()
                    return
                if key in (ord("p"), ord("P")):
                    loop.pause("USER")
                    continue
                now = monotonic()
                go = False
                if key in (ord("g"), ord("G")):
                    go = now - last_g > 0.7
                    last_g = now
                choice = loop.take(go, now)
                if choice is not None:
                    lock, actor.retry = choice
                    print(
                        "自动重抓" if actor.retry else "连续抓取",
                        lock.track.uid,
                        lock.track.xyza(),
                        flush=True,
                    )
                    task = worker.submit(
                        actor.execute, lock, read, rpc, latest_frame, stop
                    )
        finally:
            stop.set()
            cv2.destroyAllWindows()


def main():
    if (
        sys.argv[1:] != ["--after-homing", "--topcam", "centered", "--wait-run"]
        or not os.environ.get("BRIAN_STUDENT_MUX_ID")
        or os.environ.get("BRIAN_STUDENT_TOPCAM") != "centered"
    ):
        raise ValueError("请从 TUI 新版真机实验入口启动")
    from .produce_once_live import (
        BatchTracker,
        CameraView,
        LiveFeedback,
        PreviewModels,
        calibration,
        command_pipe,
        frames,
        quiet_preload,
        resolve_can,
    )

    with quiet_preload():
        actor = LiveRefeed.trained()
        serial, K, base, maps = calibration()
        models = PreviewModels(K, base)
        view = CameraView(models, BatchTracker(models))
        view.zone = zone(K, base)
    if sys.stdin.buffer.readline() != b"RUN\n":
        return
    interface = resolve_can(os.environ["NERO_RIGHT_FOLLOWER_CAN"].split(":", 1)[1])
    print(
        "真机 r8，G 启动连续抓抛，自动重抓最多一次。运行中禁止伸手。P 本件后暂停，S 请求保持并退出，不能替代急停。空区停稳后需重新确认 G。",
        flush=True,
    )
    with (
        frames(serial, maps) as stream,
        LiveFeedback(interface, js_percent=100) as feedback,
        command_pipe() as rpc,
    ):
        window(stream, view, actor, feedback.read, rpc)


if __name__ == "__main__":
    main()
