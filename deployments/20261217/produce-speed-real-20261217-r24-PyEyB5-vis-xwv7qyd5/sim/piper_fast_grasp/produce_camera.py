"""Legion TopCam read-only preview. No arm feedback or robot commands."""
import hashlib
import json
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter

import numpy as np
import cv2

from .produce_layout import CENTER, HALF
from .produce_vision import NAMES, detections
from .produce_tabletop import PreviewModels, table_plane
from .produce_occlusion import Footprint, Foreground, mark

REPORT = Path.home()/'Brian/compliant/data/calibration/reports/2026-12-14/topcam_right_2026-12-14.json'
DIGEST = '7b4ae94f7cabad528e42abb0b9e15d6e55a675d14e7079bb5895dbe1ff21a9ca'


def calibration():
    data = REPORT.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('TopCam calibration differs from the training camera')
    report = json.loads(data)
    K = np.array(report['intrinsics']['K'], float)
    D = np.array(report['intrinsics']['D'], float)
    maps = cv2.initUndistortRectifyMap(K, D, None, K, (640, 480), cv2.CV_32FC1)
    return report['camera']['serial'], K, np.array(report['T_base_camera']), maps


def supported_center(mask, x, y):
    """Allow small holes enclosed on all sides by the same current depth mask."""
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    if mask[y, x]:
        return True
    if min(x, y, w-1-x, h-1-y) < 7:
        return False
    patch = mask[y-7:y+8, x-7:x+8]
    # Reject open gaps and sparsely supported centers. Do not fill depth samples.
    if patch.mean() < .25:
        return False
    closed = cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return bool(closed[7, 7])


class CameraView:
    """Read-only image IDs. No rejected pose or image centroid can reach the policy."""
    def __init__(self, models, batch=None):
        self.batch = batch
        self.models = models
        self.count = dict.fromkeys(NAMES, 0)
        self.last = {}
        self.absent_since = {}
        self.foreground = Foreground()
        self.rejections = {}
        self.labels = {}
        self.poses = {}
        xy = CENTER + HALF*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        corners = np.column_stack((xy, np.full(4, .002), np.ones(4)))
        projected = models.K @ np.linalg.solve(models.base, corners.T)[:3]
        self.zone = np.rint((projected[:2]/projected[2]).T).astype(np.int32)

    def locate(self, name, rgb, depth, mask, cloud, initial, tracked=None):
        # Keep tracking image features after an ICP rejection, but only mark
        # a 3D measurement when the original depth/height checks pass.
        m, fp = self.models, self.models.est[name]
        if tracked is not None:
            T = tracked
        elif initial or fp.pose_last is None:
            fp.pose_last = None
            T = fp.register(K=m.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        else:
            T = fp.track_one(K=m.K, rgb=rgb, depth=depth, iteration=1)
        if fp.pose_last is not None and np.isfinite(T).all() and T[2, 3] > 0:
            p = m.K @ T[:3, 3]
            x, y = np.rint(p[:2]/p[2]).astype(int)
            if supported_center(mask, x, y):
                pose = m.refine(name, m.base @ T, cloud)
                if pose is not None:
                    projected = m.K @ np.linalg.solve(m.base, pose[:, 3])[:3]
                    u, v = np.rint(projected[:2]/projected[2]).astype(int)
                    if supported_center(mask, u, v):
                        self.poses[name] = pose
                        return 'FP 3D', (u, v)
                    self.rejections[name] = 'CENTER'
                else:
                    self.rejections[name] = getattr(m, 'rejection', 'POSE')
                return 'FP 2D', (x, y)
        fp.pose_last = None
        y, x = np.where(mask)
        return 'RGB-D', (int(x.mean()), int(y.mean()))

    def track(self, rgb, depth, stamp):
        m = self.models
        self.poses = {}
        self.rejections = {}
        if isinstance(m, PreviewModels):
            m.plane = table_plane(depth, m.K, m.base)
        fragments = []
        det = dict(detections(rgb, depth, m.K, m.base, preview=True, fragments=fragments))
        hidden = self.foreground.filter(det, rgb, depth, stamp)
        # Expire only after actual misses. GPU registration may take longer
        # than the timeout, even when the object never left the image.
        for name in self.last.keys() - det.keys():
            self.absent_since.setdefault(name, stamp)
        initial = {}
        for name, (mask, cloud) in det.items():
            center = np.median(cloud, axis=0)
            previous = self.last.get(name)
            missing = self.absent_since.pop(name, stamp)
            new = (previous is None or stamp-missing > .65
                   or np.linalg.norm(center-previous) > .055)
            if new:
                self.count[name] += 1
                self.foreground.refs.pop(name, None)
            initial[name] = new
            self.last[name] = center

        tracked = {}
        if self.batch is not None:
            names = [n for n in det if not initial[n] and m.est[n].pose_last is not None]
            if names:
                tracked = self.batch(names, rgb, depth)
        labels, marks = {}, []
        for name, (mask, cloud) in det.items():
            mode, point = self.locate(name, rgb, depth, mask, cloud, initial[name],
                                      tracked.get(name))
            if name in self.poses and depth is not None:
                self.foreground.refs[name] = Footprint.capture(mask, depth, stamp)
            from scripts.produce_wrist.bounds import clipped
            outside = clipped(mask)
            label = f'{name}-{self.count[name]}  {mode}' + ('  EDGE' if outside else '')
            labels[name] = label
            if name in self.rejections:
                label += '  ' + self.rejections[name]
            color = (95, 245, 120) if mode == 'FP 3D' and not outside else (45, 205, 255)
            marks.append((cv2.boundingRect(mask.astype(np.uint8)), point, label, color))
        for name, (box, visible) in hidden.items():
            # Explicitly unmeasured. Block the lock and the 2D TABLE fallback.
            # Never let a cached marker become a current observation.
            if stamp - self.absent_since[name] > .65:
                self.foreground.refs.pop(name, None)
                continue
            if visible:
                self.absent_since.pop(name)
                self.foreground.refs[name].stamp = stamp
            item = mark(name, self.count[name], box, visible)
            labels[name] = item[2]
            self.rejections[name] = 'OCCLUSION'
            marks.append(item)
        for box, orange in fragments:
            if any(overlap(box, item[0]) for item in marks):
                continue
            hint = 'carrot?' if orange else 'banana/lemon?'
            marks.append((box, None, hint + '  PARTIAL', (45, 205, 255)))
        self.labels = labels
        return tuple(marks), len(tracked)

    def update(self, rgb, depth, stamp):
        marks, _ = self.track(rgb, depth, stamp)
        return self.draw(rgb, marks, 'CAMERA ONLY')

    def draw(self, rgb, marks, text):
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.polylines(view, [self.zone], True, (240, 220, 0), 2, cv2.LINE_AA)
        for (x, y, w, h), point, label, color in marks:
            cv2.rectangle(view, (x, y), (x+w, y+h), color, 1)
            if point is not None:
                cv2.drawMarker(view, point, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            width = cv2.getTextSize(label, 0, .46, 1)[0][0]+12
            left, top = min(x, view.shape[1]-width), max(0, y-22)
            cv2.rectangle(view, (left, top), (left+width, top+21), (24, 27, 31), -1)
            cv2.putText(view, label, (left+6, top+15), 0, .46, color, 1, cv2.LINE_AA)
        cv2.rectangle(view, (0, 450), (640, 480), (24, 27, 31), -1)
        cv2.putText(view, text, (10, 471), 0, .49, (255, 255, 255), 1, cv2.LINE_AA)
        return view


def overlap(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return x < u+s and u < x+w and y < v+t and v < y+h


class LivePreview:
    """Main thread owns camera/GUI. Worker consumes just the newest pending RGB-D pair."""
    def __init__(self, tracker):
        self.tracker = tracker
        self.condition = Condition()
        self.pending = self.error = None
        self.stopped = False
        self.result = (None, (), 0)
        self.completed = self.frames = 0
        self.start = self.last_log = None
        self.video_fps = self.track_hz = 0.
        self.worker = Thread(target=self.run, name='produce-tracking')

    def run(self):
        counts = dict.fromkeys(NAMES, 0)
        all_three = 0
        frames = 0
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    rgb, depth, stamp = self.pending
                    self.pending = None
                marks, batch = self.tracker.track(rgb, depth, stamp)
                frames += 1
                for name in self.tracker.poses:
                    counts[name] += 1
                all_three += len(self.tracker.poses) == len(NAMES)
                if frames == 100:
                    print('3D/100', counts, 'all', all_three, flush=True)
                    counts = dict.fromkeys(NAMES, 0)
                    all_three = frames = 0
                with self.condition:
                    self.result = (stamp, marks, batch)
                    self.completed += 1
        except BaseException as exc:
            with self.condition:
                self.error = exc

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.worker.join()

    def frame(self, rgb, depth, stamp):
        now = perf_counter()
        if self.start is None:
            self.start = self.last_log = now
        with self.condition:
            if self.error is not None:
                raise self.error
            self.pending = (rgb, depth, stamp)
            self.condition.notify()
            captured, marks, batch = self.result
            elapsed = now-self.start
            if elapsed >= 2.:
                self.video_fps = self.frames/elapsed
                self.track_hz = self.completed/elapsed
                self.start, self.frames, self.completed = now, 0, 0
        self.frames += 1
        age = now-captured if captured is not None else np.inf
        if age > .25:
            marks = ()
        status = f'{age*1000:.0f} ms' if marks else ('waiting' if age > .25 else 'empty')
        text = (f'CAMERA ONLY | {len(marks)}/3 | Video {self.video_fps:.1f} fps | '
                f'Track {self.track_hz:.1f} Hz | {status} | q exit')
        if now-self.last_log >= 4:
            print('TopCam', text, 'batch', batch, [m[2] for m in marks], flush=True)
            self.last_log = now
        return self.tracker.draw(rgb, marks, text)


def preview(show):
    import pyrealsense2 as rs
    serial, K, base, maps = calibration()
    print('Loading FoundationPose for read-only TopCam preview...', flush=True)
    from .produce_camera_gpu import BatchTracker
    models = PreviewModels(K, base)
    live = LivePreview(CameraView(models, BatchTracker(models)))
    print('CUDA ICP + batched FP + latest-frame preview', flush=True)
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    align = rs.align(rs.stream.color)
    pipe = rs.pipeline()
    profile = pipe.start(config)
    live.worker.start()
    try:
        device = profile.get_device()
        if device.get_info(rs.camera_info.serial_number) != serial:
            raise ValueError('Unexpected TopCam device')
        scale = device.first_depth_sensor().get_depth_scale()
        # Skip auto-exposure settling before assigning IDs.
        for _ in range(20):
            pipe.wait_for_frames(3000)
        last = -1
        while True:
            raw = pipe.wait_for_frames(3000)
            stamp = perf_counter()
            frames = align.process(raw)
            color, distance = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not distance or color.get_frame_number() <= last:
                continue
            last = color.get_frame_number()
            rgb = cv2.remap(np.asanyarray(color.get_data()), *maps, cv2.INTER_LINEAR)
            depth = cv2.remap(np.asanyarray(distance.get_data()), *maps, cv2.INTER_NEAREST)
            show(live.frame(rgb, depth.astype(np.float32)*scale, stamp))
    finally:
        try:
            pipe.stop()
        finally:
            live.close()
