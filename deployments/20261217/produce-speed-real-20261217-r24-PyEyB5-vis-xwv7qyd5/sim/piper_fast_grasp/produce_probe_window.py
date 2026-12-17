"""Candidate r24 200 Hz preview. Controls and image rendering are device independent."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Event
from time import monotonic

import cv2
import numpy as np

WINDOW = "Legion | r24 200 Hz | RUN auto | P pause | S stop"
REASONS = {
    "USER": "手动暂停",
    "EMPTY": "空区暂停",
    "TIMEOUT": "观察超时",
    "START": "等待启动",
    "STALE": "画面过期",
    "EDGE": "轮廓贴边",
    "expired": "单件超时",
    "veto": "未通过起摆检查",
    "pause": "PPO 暂停",
    "no_target": "未重新锁定",
    "release": "未确认松爪",
    "not_settled": "未停稳",
}


@lru_cache(maxsize=1)
def font():
    from PIL import ImageFont

    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 16, index=2
    )


@lru_cache(maxsize=32)
def banner(title, detail):
    from PIL import Image, ImageDraw

    band = Image.new("RGB", (640, 59), (22, 27, 33))
    draw = ImageDraw.Draw(band)
    draw.text((10, 3), title, font=font(), fill="white")
    draw.text(
        (10, 29),
        detail,
        font=font(),
        fill="#74edb4" if "READY" in detail else "#ffce74",
    )
    return np.asarray(band)[:, :, ::-1]


from scripts.produce_wrist.supply import handle
from scripts.produce_directness.vision import Tracking


def lines(loop, lock):
    if loop.busy:
        state = "连续运行" if loop.auto else "本件后暂停"
        detail = "复查新位姿" if loop.vision.request else "运行中"
    elif not loop.auto:
        state = REASONS.get(loop.reason, loop.reason)
        detail = "已暂停，退出后重新 RUN"
    else:
        state = "自动等待"
        detail = loop.blocker if lock is None else lock.track.uid + " · READY 自动抓取"
    return (f"r24 200 Hz · 随挥 {loop.cycles} · {state}   P 本件后暂停   S 保持退出",
            "禁止伸手 · " + detail)


def window(stream, view, loop, read, rpc):
    actor = loop.actor
    stop = Event()
    task = None
    actor.peak = 0.0

    def latest_frame():
        return stamp

    with ThreadPoolExecutor(max_workers=1) as infer, ThreadPoolExecutor(max_workers=1) as worker:
        tracker=Tracking(view, infer)
        try:
            for rgb, depth, stamp in stream:
                if task is not None and task.done():
                    report = task.result()
                    if report is None:
                        return
                    loop.completed(actor.held_at)
                    print("MIT 保持已确认", report, flush=True)
                    task = None

                    # No poses collected during the stroke can arm a subsequent pick.
                    continue
                display, marks, lock = tracker.poll(loop, task, rgb, depth, stamp, read)
                image = view.draw(display, marks, "")
                labels = lines(loop, lock)
                cv2.imshow(WINDOW, np.vstack([image[:450], banner(*labels)]))
                key = cv2.waitKey(1) & 255
                if (
                    key in (27, ord("q"), ord("Q"), ord("s"), ord("S"))
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    stop.set()
                    if task is not None:
                        task.result()
                    return
                if handle(loop, lock, monotonic(), key):
                    print("r24 200 Hz PPO", lock.track.uid, lock.track.xyza(), flush=True)
                    task = worker.submit(
                        actor.execute, lock, read, rpc, latest_frame, stop
                    )
        finally:
            stop.set()
            cv2.destroyAllWindows()
