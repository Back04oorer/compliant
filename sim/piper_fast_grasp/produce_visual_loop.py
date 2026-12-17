"""Three-prop FoundationPose and direct PPO. Actuators exist only in MuJoCo."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import subprocess
from pathlib import Path
from time import perf_counter, sleep

import cv2
import mujoco
import numpy as np

from . import produce_direct as direct, produce_fast as fast, produce_ppo as ppo
from .foundation_pose import camera_intrinsics
from .produce_vision import Models, Tracker, NAMES


class Unavailable(RuntimeError):
    pass


class Selector(ppo.Agent):
    def choose(self, t, last=None):
        available = t.vision.ready(t.d.time) - {last}
        if not available:
            raise Unavailable('No fresh, stable target')
        if not available & self.remaining:
            self.remaining.update(NAMES)
        mask = [n in available & self.remaining for n in NAMES]
        t.locked = None
        name = NAMES[self.act(t, ppo.SELECT, last, mask)]
        self.remaining.remove(name)
        tr = t.vision.tracks[name]
        t.locked = (name, tr.uid, tr.xyza())
        t.vision.events.append(('select', tr.uid))
        return name


def overlay(rgb, vision, text):
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    m = vision.models
    for n, tr in vision.tracks.items():
        if n == vision.held:
            continue
        p = m.K @ np.linalg.solve(m.base, tr.pose)[:3, 3]
        x, y = np.rint(p[:2]/p[2]).astype(int)
        ready = n in vision.ready(vision.stamp)
        color = (90, 255, 90) if ready else (60, 160, 255)
        cv2.drawMarker(view, (x, y), color, cv2.MARKER_CROSS, 18, 2)
        label = tr.uid if ready else tr.uid+' ?'
        cv2.putText(view, label, (x-32, y-16), 0, .5, (0, 0, 0), 3)
        cv2.putText(view, label, (x-32, y-16), 0, .5, color, 1, cv2.LINE_AA)
    cv2.rectangle(view, (0, 445), (640, 480), (32, 32, 32), -1)
    cv2.putText(view, text, (12, 468), 0, .53, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def display(view):
    cv2.imshow('NERO | Produce FP', view)
    if cv2.waitKey(1) & 255 in (27, ord('q')):
        raise KeyboardInterrupt


@contextmanager
def recording(args):
    if not args.video:
        yield None
        return
    args.video.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '640x480', '-r', str(args.hz), '-i', '-', '-an', '-c:v', 'libx264',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        yield proc.stdin
    if proc.returncode:
        raise RuntimeError('Video encoding failed')


class VisualTable(direct.Direct):
    def connect(self, renderer, args, worker):
        self.worker = worker
        self.future = None
        self.renderer, self.args = renderer, args
        self.camera = self.m.camera('grasp_top').id
        K = camera_intrinsics(self.m, self.camera, 640, 480)
        mujoco.mj_forward(self.m, self.d)
        base = np.eye(4)
        base[:3, :3] = self.d.cam_xmat[self.camera].reshape(3, 3) @ np.diag([1., -1., -1.])
        base[:3, 3] = self.d.cam_xpos[self.camera]
        self.models = Models(K, base)
        self.frame = self.after_tick

    def capture(self, label, *, wait=False):
        r = self.renderer
        r.update_scene(self.d, camera=self.camera)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        self.future = self.worker.submit(self.vision.process, rgb, depth, self.d.time,
                                         self.vision.request())
        if wait or self.args.lockstep:
            self.finish_frame()
        if self.args.view or self.video:
            view = overlay(rgb, self.vision, f'SIM  {self.d.time:.2f}s   {label}')
            if self.video:
                self.video.write(view.tobytes())
            if self.args.view:
                display(view)
        self.next_capture += 1/self.args.hz

    def finish_frame(self):
        if self.future is not None:
            self.vision.accept(*self.future.result())
            self.future = None

    def reset(self, seed):
        super().reset(seed)
        self.vision = Tracker(self.models)
        self.locked = None
        self.next_capture = self.d.time
        self.errors = []
        self.actions = 0
        self.capture('register', wait=True)
        for _ in range(3):
            mujoco.mj_step(self.m, self.d, nstep=round(1000/self.args.hz))
            self.capture('verify', wait=True)
            if len(self.vision.ready(self.d.time)) == 3:
                break

        self.ticks = []
        self.epoch = perf_counter()
        self.origin = self.d.time

    def visual_pose(self, name):
        if self.locked and name == self.locked[0]:
            return self.locked[2]
        if name in self.vision.ready(self.d.time):
            return self.vision.tracks[name].xyza()
        # Neutral selector features for masked slots. Never query a body pose.
        return np.array([-.41, 0., .02]), 0.

    def act(self, *args, **kwargs):
        self.actions += 1
        if not self.args.lockstep:
            delay = self.epoch + (self.d.time-self.origin) - perf_counter()
            if delay > 0:
                sleep(delay)
        self.ticks.append(perf_counter())
        return super().act(*args, **kwargs)

    def after_tick(self, table, name, phase):
        # The simulator provides gripper contact events and independent evaluation.
        if self.vision.held is None and phase in ('close', 'lift'):
            if self.contacts(name)[0] == ppo.toss.FINGERS:
                self.vision.grasp(name)
        if self.vision.held == name and phase == 'swing' and not self.contacts(name)[0]:
            self.vision.release(name)
        if self.future and self.future.done():
            self.finish_frame()
        if self.d.time+1e-7 >= self.next_capture and self.future is None:
            self.capture(f'{phase}  {self.locked[1]}')
            self.next_capture = max(self.next_capture, self.d.time)
        if phase in ('approach', 'transfer', 'descend'):
            target, uid, (xyz, yaw) = self.locked
            current = self.vision.tracks.get(target)
            if current is None or current.uid != uid:
                raise Unavailable(f'{uid} lost before closure')
            if not current.misses:
                pos, angle = current.xyza()
                if np.linalg.norm(pos-xyz) > .010 or np.cos(angle-yaw) < .99:
                    raise Unavailable(f'{uid} moved before closure')
            if self.d.time-current.stamp > .40:
                raise Unavailable(f'{uid} stale before closure')

    def cycle(self, name, params):
        # Ground truth only for reporting. The target was selected and latched from RGB-D.
        _, uid, (xyz, yaw) = self.locked
        actual = self.d.body(name)
        err = yaw-np.arctan2(actual.xmat[3], actual.xmat[0])
        self.errors.append(dict(uid=uid, xy_mm=round(float(np.linalg.norm(
            xyz[:2]-actual.xpos[:2])*1000), 3), yaw_deg=round(float(np.degrees(
            np.arctan2(np.sin(err), np.cos(err)))), 2)))
        return super().cycle(name, params)


def simulate(args):
    t = VisualTable()
    t.actor = direct.load(Path('outputs/produce_dr_01/long.npz'))
    weights = ppo.load(fast.CHECKPOINT)
    with (mujoco.Renderer(t.m, 480, 640) as renderer, ThreadPoolExecutor(1) as worker,
          recording(args) as t.video):
        t.connect(renderer, args, worker)
        rows = []
        failure = None
        start = perf_counter()
        try:
            for row in fast.run(t, weights, args.seed, args.count or None, selector=Selector):
                rows.append(row)
                print(row['index'], row['name'], row['status'], flush=True)
        except Unavailable as error:
            failure = str(error)
        t.finish_frame()
        elapsed = perf_counter()-start
        gaps = 1000*np.diff(t.ticks)
        cadence = {} if not gaps.size else dict(hz=round(1000/gaps.mean(), 2),
            gap_ms_p95_max=np.round([np.percentile(gaps, 95), gaps.max()], 2).tolist())
        report = dict(control=cadence, lockstep=args.lockstep, seed=args.seed, requested=args.count, verified=sum(
            r['status']=='ok' for r in rows), failure=failure, rows=rows, errors=t.errors,
            updates_while_held=t.vision.updates_while_held,
            events=t.vision.events, frames=len(t.vision.elapsed), actions=t.actions,
            wall_s=round(elapsed, 3), vision_ms_p50_p95=np.round(
                np.percentile(t.vision.elapsed, [50, 95]), 2).tolist())
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k != 'rows'}), flush=True)
        return bool(args.count) and report['verified'] == args.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lockstep', action='store_true', help='Wait for every frame in sim time')
    parser.add_argument('--camera', action='store_true', help='Read-only Legion D435 preview, no PPO')
    parser.add_argument('--view', action='store_true')
    parser.add_argument('--video', type=Path, help='Record a lockstep simulation to a new MP4')
    parser.add_argument('--count', type=int, default=6, help='0 loops until interrupted or a failed check')
    parser.add_argument('--seed', type=int, default=410000)
    parser.add_argument('--hz', type=int, choices=range(5, 31), default=15)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.count < 0 or args.seed < 0:
        parser.error('Expected nonnegative count and seed')
    if args.video:
        if args.camera or args.video.exists():
            parser.error('Recording requires simulation and a new file')
        args.lockstep = True
    try:
        if args.camera:
            from .produce_camera import preview
            preview(display)
        elif not simulate(args):
            raise SystemExit(1)
    except KeyboardInterrupt:
        pass
    finally:
        if args.view or args.camera:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
