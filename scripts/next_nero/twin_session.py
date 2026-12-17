"""Passive NEXT observer and H5 playback share the same sample-by-sample path."""
from collections import deque
from contextlib import closing, nullcontext
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
import os
import threading
import time

import h5py
import mujoco as mj
import numpy as np

from can_by_serial import resolve_can
from .pipeline import KEYS, Monitor, inspect_file
from .stream import Decoder, HISTORY, PERIOD, listen
from .twin import ARMS, DT, Twin


def replay(path, realtime):
    with h5py.File(path) as f:
        for key in sorted(f):
            ep = f[key]
            stamps = ep["joint_pos/timestamps"][:]
            rows = np.stack([ep[key]["data"][:] for key in KEYS], axis=1)
            yield None  # never join two recording episodes, even on consecutive ticks
            start = time.monotonic()
            for i, (stamp, row) in enumerate(zip(stamps, rows)):
                if realtime:
                    time.sleep(max(0, start+i*DT-time.monotonic()))
                yield int(stamp), row


def columns():
    yield from ("timestamp_ns", "segment", "step")
    for field in ("cmd_rad", "motor_nm", "residual_nm", "applied_nm", *(n+"_rad" for n in ARMS)):
        for i in range(1, 8):
            yield f"{field}_j{i}"
    for name in ARMS:
        for axis in "xyz":
            yield f"{name}_{axis}_m"


class Session:
    def __init__(self, monitor, sign):
        self.monitor = monitor
        self.twin = Twin(sign)
        self.stop = threading.Event()
        self.reset = threading.Event()
        self.latest = None
        self.message = "WAITING"
        self.history = deque(maxlen=300)

    def gap(self):
        self.monitor.buffer.rows.clear()
        self.monitor.last = self.twin.last = None
        self.history.clear()
        self.latest = None
        self.message = "SIGNAL GAP"

    def consume(self, rows, folder, live, seconds):
        start = report = time.monotonic()
        samples = 0
        with closing(rows), (folder/"motion.csv").open("x") as out:
            log = csv.writer(out)
            log.writerow(columns())
            for row in rows:
                now = time.monotonic()
                if self.stop.is_set() or (seconds and (now-start if live else samples*DT) >= seconds):
                    break
                if row is None:
                    self.gap()
                    continue
                stamp, values = row
                samples += 1
                if self.monitor.last is not None and stamp-self.monitor.last != PERIOD:
                    self.gap()
                residual = self.monitor.update(stamp, values)
                if residual is None:
                    self.message = f"WARMUP  {len(self.monitor.buffer.rows)} / {HISTORY}"
                    continue
                if self.reset.is_set():
                    self.twin.last = None
                    self.history.clear()
                    self.reset.clear()
                f = self.twin.advance(stamp, values, residual)
                log.writerow((stamp, f.segment, f.steps, *f.cmd, *f.motor, *f.residual,
                              *f.torque, *f.q.flat, *f.xyz.flat))
                self.history.append(f.xyz[:2])
                self.latest = f, tuple(self.history), time.monotonic()
                if now-report >= 1:
                    print(f"段 {f.segment}  {f.steps*DT:.2f}s  末端 RMSE (mm)  "
                          f"NEXT {f.rmse[0,0]:.2f}  零外力 {f.rmse[1,0]:.2f}  电机 {f.rmse[2,0]:.2f}")
                    out.flush()
                    report = now
        t = self.twin
        scores = dict(segments=t.segment, comparisons=t.total)
        if t.total:
            for name, (tcp, joint) in zip(ARMS[1:], np.sqrt(t.sums/t.total)):
                scores[name] = dict(tcp_rmse_mm=float(tcp), joint_rmse_deg=float(joint))
        (folder/"summary.json").write_text(json.dumps(scores, indent=2))
        print("对比结果", scores)
        if not t.total and not self.stop.is_set():
            raise ValueError("没有连续的有效对比帧，请检查 MIT 反馈和时长")


def run(args, root, metadata, model_dir):
    live = args.data is None
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("时长须为正数")
    if not args.text and not os.getenv("DISPLAY"):
        raise ValueError("请在图形桌面启动数字孪生，或使用 --text 仅记录数值")
    if live:
        binding = metadata["binding"]
        if not binding:
            raise ValueError("缺少 NERO_RIGHT_FOLLOWER_CAN")
        interface = resolve_can(binding[7:]) if binding.startswith("serial:") else binding
        rows = listen(interface, Decoder())
        source = f"CAN {interface}"
    else:
        if len(args.data) != 1:
            raise ValueError("孪生回放每次指定一个 H5")
        inspect_file(args.data[0], metadata)
        rows = replay(args.data[0], not args.text)
        source = str(args.data[0])
    monitor = Monitor(model_dir, metadata)
    # Prime the CPU kernels before opening SocketCAN. Discard all synthetic history.
    for i in range(HISTORY):
        monitor.update(i*PERIOD, np.zeros((5, 7), np.float32))
    session = Session(monitor, args.sign)
    session.gap()
    session.message = "WAITING FOR MIT"
    folder = root/"twin"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    info = dict(source=source, model=str(model_dir), sign=args.sign, hz=100, live=live,
                scene="d435_right_20261214", mujoco=mj.__version__)
    (folder/"session.json").write_text(json.dumps(info, indent=2))
    print("只读数字孪生", source, "· NEXT 方向", args.sign, "· 保存到", folder)
    print("终端 Ctrl+C 结束。" if args.text else "窗口 R 重新对齐，Q 退出。")
    viewer = nullcontext()
    if not args.text:
        from .twin_view import Viewer
        viewer = closing(Viewer(session.twin, live))
    with viewer as view, ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(session.consume, rows, folder, live, args.seconds)
        try:
            if view is None:
                while not worker.done():
                    time.sleep(.05)
            else:
                view.show(session, worker)
        finally:
            session.stop.set()
    worker.result()
