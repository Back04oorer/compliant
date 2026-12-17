"""Legion loop window. A new placement after an empty frame never starts motion."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

import cv2
import numpy as np

from .produce_recovery import CENTER, HALF
from .produce_recovery_real import LiveSession


def zone(K, base):
    xy = CENTER + HALF * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = np.column_stack((xy, np.full(4, 0.002), np.ones(4)))
    pix = K @ np.linalg.solve(base, corners.T)[:3]
    return np.rint((pix[:2] / pix[2]).T).astype(np.int32)


WINDOW = "Legion | r9 ARC -Y | G starts LOOP | KEEP CLEAR"


def window(stream, view, loop, read, rpc):
    actor = loop.actor
    stop = Event()
    task = None
    last_g = -np.inf
    actor.peak = 0.0

    def latest_frame():
        return stamp

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for rgb, depth, stamp in stream:
                if task is not None and task.done():
                    report = task.result()
                    if report is None:
                        return
                    loop.completed(actor.held_at)
                    print("MIT 保持已确认", report, flush=True)
                    task = None

                    last_g = monotonic()
                    # No poses collected during the stroke can arm a subsequent pick.
                    continue
                lock = None
                if task is not None:
                    marks = ()
                    status = "MOVING | " + (
                        "P: pause after pick" if loop.auto else "pausing after pick"
                    )
                    request = loop.vision.request
                    if request is not None:
                        marks, _ = view.track(rgb, depth, stamp)
                        request.update(view, stamp, monotonic())
                        status = "PPO | checking new FP 3D"
                else:
                    marks, _ = view.track(rgb, depth, stamp)
                    state = actor.read_checked(read)
                    lock = loop.observe(view, stamp, monotonic(), state)
                    if loop.quiet < 2:
                        status = "WAIT FOR HOLD | KEEP CLEAR"
                    elif lock is not None:
                        status = (
                            ("AUTO" if loop.auto else "READY | G: start loop")
                            + " | "
                            + lock.track.uid
                        )
                    else:
                        status = (
                            "WAIT 3D / SPACE"
                            if loop.auto
                            else "PAUSED | " + loop.reason
                        )
                image = view.draw(
                    rgb, marks, f"r9 | throws {loop.cycles} | " + status + " | S: stop"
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
                if lock is not None and loop.start(lock, now, go):
                    print("r9 PPO", lock.track.uid, lock.track.xyza(), flush=True)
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
        loop = LiveSession()
        serial, K, base, maps = calibration()
        models = PreviewModels(K, base)
        view = CameraView(models, BatchTracker(models))
        view.zone = zone(K, base)
    if sys.stdin.buffer.readline() != b"RUN\n":
        return
    interface = resolve_can(os.environ["NERO_RIGHT_FOLLOWER_CAN"].split(":", 1)[1])
    print(
        "真机 r9，G 启动连续抓抛，PPO 自主重抓，30×30 cm 抓取中心，边缘可能拒绝。运行中禁止伸手。P 本件后暂停，S 请求保持并退出，不能替代急停。空区停稳后需重新确认 G。",
        flush=True,
    )
    with (
        frames(serial, maps) as stream,
        LiveFeedback(interface, js_percent=100) as feedback,
        command_pipe() as rpc,
    ):
        window(stream, view, loop, feedback.read, rpc)


if __name__ == "__main__":
    main()
