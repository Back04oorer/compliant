"""Legion desktop child of the existing M → RUN right-follower session."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import sys
from threading import Event
import time

import torch  # initialize CUDA libraries before RealSense
import cv2
import numpy as np
import pyrealsense2 as rs

from can_by_serial import resolve_can
from student_feedback import LiveFeedback
from .student_right import command_pipe, quiet_preload
from .produce_camera import calibration, CameraView, PreviewModels
from .produce_camera_gpu import BatchTracker
from .produce_once import OneShot, Selection, execute

WINDOW = 'Legion | Right NERO | ONE TOSS'


@contextmanager
def frames(serial, maps):
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    align = rs.align(rs.stream.color)
    pipe = rs.pipeline()
    profile = pipe.start(config)
    try:
        device = profile.get_device()
        if device.get_info(rs.camera_info.serial_number) != serial:
            raise ValueError('D435 序列号与标定不符')
        scale = device.first_depth_sensor().get_depth_scale()
        for _ in range(20):
            pipe.wait_for_frames(3000)

        def stream():
            last = -1
            while True:
                raw = pipe.wait_for_frames(3000)
                stamp = time.monotonic()
                pair = align.process(raw)
                color, depth = pair.get_color_frame(), pair.get_depth_frame()
                if not color or not depth or color.get_frame_number() <= last:
                    continue
                last = color.get_frame_number()
                rgb = cv2.remap(np.asanyarray(color.get_data()), *maps, cv2.INTER_LINEAR)
                z = cv2.remap(np.asanyarray(depth.get_data()), *maps, cv2.INTER_NEAREST)
                yield rgb, z.astype(np.float32)*scale, stamp

        yield stream()
    finally:
        pipe.stop()


def window(stream, view, actor, feedback, rpc):
    selector = Selection()
    # Project the short axis of the shared mat as a placement hint.
    guide = np.rint((view.zone[[0, 1]]+view.zone[[3, 2]])/2.).astype(int)
    a, b = guide
    stop = Event()
    task = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for rgb, depth, stamp in stream:
                if task is None:
                    marks, _ = view.track(rgb, depth, stamp)
                    selection, status = selector.update(view, stamp, time.monotonic())
                elif task.done():
                    return task.result()
                else:
                    # Continue capturing live images. The actor uses the original
                    # stationary lock and proprioception through gripper occlusion.
                    marks, status = (), 'RUNNING | S: hold'
                image = view.draw(rgb, marks, status+' | Q: exit')
                if task is None and selection is None:
                    cv2.line(image, tuple(a), tuple(b), (240, 215, 60), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, image)
                key = cv2.waitKey(1) & 255
                if key in (27, ord('q'), ord('Q'), ord('s'), ord('S')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    stop.set()
                    return task.result() if task else None
                if key in (ord('g'), ord('G')) and task is None and selection:
                    print('单次锁定', selection.track.uid, selection.track.xyza(),
                          '模型高度换算 mm', round(selection.dz*1000, 2), flush=True)
                    task = worker.submit(execute, actor, selection, feedback, rpc, lambda: stamp, stop)
        finally:
            stop.set()
            cv2.destroyAllWindows()


def main():
    if (sys.argv[1:] != ['--after-homing', '--topcam', 'centered', '--wait-run']
            or not os.environ.get('BRIAN_STUDENT_MUX_ID')
            or os.environ.get('BRIAN_STUDENT_TOPCAM') != 'centered'):
        raise ValueError('请从 TUI 单次上抛入口启动')
    with quiet_preload():
        actor = OneShot()
        serial, K, base, maps = calibration()
        models = PreviewModels(K, base)
        view = CameraView(models, BatchTracker(models))
    if sys.stdin.buffer.readline() != b'RUN\n':
        return
    interface = resolve_can(os.environ['NERO_RIGHT_FOLLOWER_CAN'].split(':', 1)[1])
    print('只放一件。READY 后按 G 单次抓抛，S 保持，Q 退出。S 不是急停。', flush=True)
    with frames(serial, maps) as stream, LiveFeedback(interface, js_percent=100) as feedback, command_pipe() as rpc:
        report = window(stream, view, actor, feedback.read, rpc)
        if report:
            print('单次指令已完成，MIT 保持已确认。落点需现场确认。', report, flush=True)
        else:
            print('已退出单次测试。', flush=True)


if __name__ == '__main__':
    main()
