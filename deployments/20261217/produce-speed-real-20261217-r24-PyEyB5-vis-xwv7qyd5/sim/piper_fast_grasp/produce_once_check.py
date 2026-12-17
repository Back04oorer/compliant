"""Offline driver for the same one-shot control loop. No ROS, camera or CAN."""
from threading import Event
import time
import json
import sys
from types import SimpleNamespace

import numpy as np

from .produce_continuous import Continuous, toss
from .produce_once import Lock, OneShot, execute
from .produce_vision import Track


class SimFollower:
    def __init__(self, name, seed=620000):
        t = self.table = Continuous(seed)
        t.offer(name)
        self.name = name
        t.width = t.delayed = .076
        t.d.qpos[t.fingers] = [.038, -.038]
        for _ in range(20):
            t.tick(t.home, .076)
        obj = t.d.body(name)
        pose = np.eye(4)
        pose[:3, :3] = obj.xmat.reshape(3, 3)
        pose[:3, 3] = obj.xpos
        self.track = Track(name+'-1', pose, time.monotonic(), 2)
        self.events = []
        self.targets = []
        self.lift = 0.

    def read(self):
        t = self.table
        return SimpleNamespace(q=t.d.qpos[t.pos].tolist(), qd=t.d.qvel[t.vel].tolist(),
                               width=-np.diff(t.d.qpos[t.fingers]).item(), ready=True,
                               stamp=time.monotonic())

    def __call__(self, op, **request):
        self.events.append(op)
        t = self.table
        if op == 'start':
            state = self.read()
            return [*state.q, state.width]
        if op == 'target':
            target = request['target']
            self.targets.append(request)
            t.tick(target[:7], target[7])
            self.lift = max(self.lift, float(t.d.body(self.name).xipos[2]-self.track.pose[2, 3]))
            contacts, fault = t.contacts(self.name)
            if fault:
                raise RuntimeError(fault)
            return dict(target=target, action_id=request['action_id'])
        if op == 'hold':
            state = self.read()
            self.hold = state.q, state.width
            return
        raise ValueError(op)

    def result(self):
        t = self.table
        for _ in range(130):
            t.tick(*self.hold)
        return dict(name=self.name, lift_mm=round(self.lift*1000), peak_rad_s=round(t.peak, 3),
                    tray=bool('tray_base' in t.contacts(self.name)[0] and toss.contained(*t.bounds(self.name))))


def check():
    if sys.argv[1:2] == ['--legion']:
        from .produce_once_live import calibration
        calibration()
    traces = []
    actor = OneShot()
    for name in toss.NAMES:
        sim = SimFollower(name)
        report = execute(actor, Lock(name, sim.track), sim.read, sim, time.monotonic, Event(), pace=False)
        result = sim.result()
        print('OFFLINE', report, result, flush=True)
        if not result['tray'] or result['lift_mm'] < 100 or sim.events.count('hold') != 1:
            raise RuntimeError(result)
        traces.append(sim.targets)
    if sys.argv[1:2] == ['--legion']:
        with open(sys.argv[2], 'w') as f:
            json.dump(traces, f, allow_nan=False)


if __name__ == '__main__':
    check()
