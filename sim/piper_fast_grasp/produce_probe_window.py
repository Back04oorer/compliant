"""Candidate r10 preview. Controls and image rendering are device independent."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Event
from time import monotonic

import cv2
import numpy as np

WINDOW = "Legion | r10 | G start | P pause | S stop"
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


class Controls:
    def __init__(self):
        self.last_g = -np.inf
        self.notice = ""
        self.until = 0.0

    def lines(self, loop, lock, now):
        if loop.busy:
            current = "本件后暂停" if not loop.auto else "连续运行"
            detail = "PPO 正在复查新位姿" if loop.vision.request else "运行中，请勿伸手"
        else:
            current = "自动接续" if loop.auto else REASONS.get(loop.reason, loop.reason)
            detail = loop.blocker
            if lock is not None:
                detail = lock.track.uid + (
                    " · 自动接续" if loop.auto else " · READY   清场后按 G 启动连续抓抛"
                )
        if now < self.until:
            detail = self.notice
        return (
            f"r10 · 已抛 {loop.cycles} · {current}      P 本件后暂停    S 保持退出",
            detail,
        )

    def handle(self, loop, lock, now, key):
        if key in (ord("P"), ord("p")):
            loop.pause("USER")
            self.until = 0.0
            return False
        pressed = key in (ord("G"), ord("g"))
        if pressed:
            elapsed = now - self.last_g
            self.last_g = now
            if loop.busy:
                why = "正在执行，本次按键不排队"
            elif lock is None:
                why = loop.blocker
            elif elapsed <= 0.7 and not loop.auto:
                why = "请松开 G，间隔 0.7 秒后再按"
            else:
                why = ""
            if why:
                self.reject(why, now)
                return False
        if lock is None or loop.busy or not (loop.auto or pressed):
            return False
        if not loop.start(lock, now, go=pressed):
            loop.pause("STALE")
            self.reject("目标已失效，等待新的 READY", now)
            return False
        self.until = 0.0
        return True

    def reject(self, why, now):
        self.notice = "G 未启动 · " + why
        self.until = now + 1.1
        print(self.notice, flush=True)


def window(stream, view, loop, read, rpc):
    actor = loop.actor
    stop = Event()
    task = None
    controls = Controls()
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

                    controls.last_g = monotonic()
                    # No poses collected during the stroke can arm a subsequent pick.
                    continue
                lock = None
                if task is not None:
                    marks = ()
                    request = loop.vision.request
                    if request is not None:
                        marks, _ = view.track(rgb, depth, stamp)
                        request.update(view, stamp, monotonic())
                else:
                    marks, _ = view.track(rgb, depth, stamp)
                    state = actor.read_checked(read)
                    lock = loop.observe(view, stamp, monotonic(), state)
                image = view.draw(rgb, marks, "")
                lines = controls.lines(loop, lock, monotonic())
                cv2.imshow(WINDOW, np.vstack([image[:450], banner(*lines)]))
                key = cv2.waitKey(1) & 255
                if (
                    key in (27, ord("q"), ord("Q"), ord("s"), ord("S"))
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    stop.set()
                    if task is not None:
                        task.result()
                    return
                if controls.handle(loop, lock, monotonic(), key):
                    print("r10 PPO", lock.track.uid, lock.track.xyza(), flush=True)
                    task = worker.submit(
                        actor.execute, lock, read, rpc, latest_frame, stop
                    )
        finally:
            stop.set()
            cv2.destroyAllWindows()
