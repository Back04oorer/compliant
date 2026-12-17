"""Legion operator window for manual, single-target triggers in one MIT session."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

import cv2
import numpy as np

from .produce_arc65_real import LiveArc
from .produce_speed_real import CENTER, HALF, Selector

WINDOW = "Legion | RIGHT ARM LIVE | r7 ARC PPO -Y | G moves arm"


def zone(K, base):
    xy = CENTER + HALF * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = np.column_stack((xy, np.full(4, 0.002), np.ones(4)))
    p = K @ np.linalg.solve(base, corners.T)[:3]
    return np.rint((p[:2] / p[2]).T).astype(np.int32)


def window(stream, view, actor, read, rpc):
    selector = Selector()
    stop = Event()
    task = None
    last_g = -np.inf

    def latest_frame():
        return stamp

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for rgb, depth, stamp in stream:
                lock = None
                if task is not None and task.done():
                    result = task.result()
                    if result is None:
                        return
                    print(
                        "已确认 MIT 保持，抓取结果需目视确认。漏抓时等待 RETRY，松开再按 G。",
                        result,
                        flush=True,
                    )
                    task = None
                    selector = Selector()
                    last_g = monotonic()
                    # Discard the frame that may have arrived during follow-through.
                    continue
                if task is not None:
                    marks, status = (), "MOVING | S: hold"
                else:
                    marks, _ = view.track(rgb, depth, stamp)
                    lock, status = selector.update(view, stamp, monotonic())
                    if lock and (stamp <= actor.held_at or stamp - last_g < 0.7):
                        lock, status = None, "HOLD | release G and wait"
                    elif lock and lock.track.uid == actor.last_uid:
                        status = f"RETRY {lock.track.uid} | G: retry once"
                image = view.draw(rgb, marks, "REAL r7 -Y | " + status + " | Q: exit")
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
                if key in (ord("g"), ord("G")):
                    last_g = monotonic()
                    if lock is not None and task is None:
                        print("真机锁定", lock.track.uid, lock.track.xyza(), flush=True)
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
        actor = LiveArc.trained()
        serial, K, base, maps = calibration()
        models = PreviewModels(K, base)
        view = CameraView(models, BatchTracker(models))
        view.zone = zone(K, base)
    if sys.stdin.buffer.readline() != b"RUN\n":
        return
    interface = resolve_can(os.environ["NERO_RIGHT_FOLLOWER_CAN"].split(":", 1)[1])
    print(
        "真机低弧线 r7。−Y 方向可越过原接料盘，每次清场确认后按 G 一次，S 请求保持并退出，Q 退出。S 不能替代急停。",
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
