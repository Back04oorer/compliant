"""A single camera lock, approach, pick and learned upswing, using measured feedback."""
from dataclasses import dataclass, replace
import time

import mujoco
import numpy as np

from . import produce_layout as layout
from .produce_continuous import PickSwing, flow, arc, direct, toss
from .produce_vision import Track, Tracker, NAMES
from .produce_tabletop import Z_SCALE
from .student_trial import jaw_waypoint


def in_training_area(name, pose):
    """Same support as produce_layout.sample, including the reversed wrist branch."""
    xy = pose[:2, 3]
    angle = np.arctan2(pose[1, 0], pose[0, 0])
    wrist = (angle+np.pi/2) % np.pi-np.pi/2
    center, axes, half = layout.rectangles(name, xy, angle)[0]
    return (np.all(np.abs(center-layout.CENTER)+half@np.abs(axes) <= layout.HALF-.007)
            and abs(wrist) <= 1. and abs(wrist-np.arctan2(-xy[1], -xy[0])) < .61
            and np.linalg.norm(xy) < .477 and xy[0] < -.315)


@dataclass(frozen=True)
class Lock:
    name: str
    track: Track
    dz: float = 0.  # Simulated observations already use the training mesh origin.

    @classmethod
    def camera(cls, name, track, measured_support):
        # TopCam fits thinner meshes. Express the same table contact in the
        # original PPO mesh frame, retaining the observed XY, yaw and Z residual.
        return cls(name, track, measured_support*(1./Z_SCALE[name]-1.))


class Selection:
    """Reuse the two-frame 3D and freshness criteria of the visual PPO."""
    def __init__(self):
        self.tracker = Tracker(None)

    def update(self, view, stamp, now):
        t = self.tracker
        poses = {n: (t.tracks[n].uid if n in t.tracks else None, view.poses.get(n)) for n in NAMES}
        t.accept(stamp, poses, now-stamp)
        if len(view.labels) != 1:
            return None, 'Place ONE prop'
        name = next(iter(view.labels))
        if name not in t.ready(now):
            return None, 'Waiting for stable FP 3D'
        if 'EDGE' in view.labels[name] or not in_training_area(name, view.poses[name]):
            return None, 'Center prop along cyan line'
        track = replace(t.tracks[name], uid=f'{name}-{view.count[name]}')
        lock = Lock.camera(name, track, view.models.support[name])
        return lock, f'READY {track.uid} | G: toss ONCE'


class OneShot(PickSwing):
    """MuJoCo computes forward kinematics only. No simulated feedback or contacts."""
    def __init__(self):
        super().__init__()
        self.head = direct.load(flow.INCLINE/'selected.npz')
        self.learning = False
        self.monitor = arc.FlightCheck()
        self.samples = []

    def visual_pose(self, name):
        return self.locked

    def begin(self, selection, seed):
        self.first = True
        name = selection.name
        xyz, yaw = selection.track.xyza()
        xyz[2] += selection.dz
        self.locked = xyz, yaw
        self.width = seed[7]
        self.d.ctrl[:7] = seed[:7]
        self.above(name)
        self.steps = self.motion_steps(name)

    def motion_steps(self, name):
        yield from self.reach_commands(name, 'approach')
        yield from self.pick_throw(name, self.pick_params(name))
        if self.timing['open_tick'] is None:
            raise RuntimeError('PPO 未发出全开指令')

    def next_target(self, state):
        d = self.d
        d.qpos[self.pos] = state.q
        d.qvel[self.vel] = state.qd
        d.qpos[self.fingers] = [state.width/2, -state.width/2]
        mujoco.mj_forward(self.m, d)
        command = next(self.steps, None)
        if command is None:
            return None
        phase, q, gap = command
        d.ctrl[:7] = self.pd_target(phase, q, gap)
        self.width = float(jaw_waypoint(gap, self.width, state.width, toss.DT, fast_close=True))
        return phase, [*d.ctrl[:7].tolist(), self.width], gap


def execute(actor, selection, feedback, rpc, frame_time, stop, *, pace=True):
    """Exactly one start/hold pair. Each step uses the current measured arm state."""
    name, track = selection.name, selection.track
    state = feedback()
    if not state.ready or np.max(abs(np.asarray(state.q)-actor.home)) > .02:
        raise ValueError('右从臂未在 MIT 起姿，请从 M 重新回位')
    if not 0 <= time.monotonic()-track.stamp <= .20:
        raise ValueError('所选 FP 3D 帧已过期')
    seed = rpc('start', phase='run', profile='mit_sysid_121443_v5', control_hz=100)
    reason = '单次中断'
    try:
        actor.begin(selection, seed)
        start = deadline = time.monotonic()
        count = 0
        while not stop.is_set():
            state = feedback()
            command = actor.next_target(state)
            if command is None:
                reason = '单次随挥完成'
                return dict(steps=count, seconds=time.monotonic()-start, **actor.timing)
            phase, target, gap = command
            reply = rpc('target', action_id=count+1, phase=phase, target=target, jaw_request=gap,
                        q_in=list(state.q), qd_in=list(state.qd), width_in=state.width,
                        feedback_time=state.stamp, image_time=frame_time(),
                        pose_time=track.stamp, pose=track.pose.tolist(), fruit=name, uid=track.uid,
                        mesh_dz=selection.dz)
            if not isinstance(reply, dict) or reply['action_id'] != count+1 or reply['target'] != target:
                raise RuntimeError(f'第 {count+1} 步缺少匹配的回执')
            count += 1
            if pace:
                deadline = max(deadline+toss.DT, time.monotonic())
                stop.wait(deadline-time.monotonic())
        reason = '手动停止'
    finally:
        rpc('hold', reason=reason)
