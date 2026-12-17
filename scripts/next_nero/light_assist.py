"""V3.2 local friction assist, sampled at 100 Hz. No ROS, SDK or CAN."""
from collections import deque
import math
import numpy as np

# Static friction fit from D435_20261214. Values in joint N m, never motor current.
FRICTION = np.array([.91022423, 1.30943406, .89121701, 1.13084063,
                     .27892321, .35826307, .23586491])
CAP = np.minimum(.45*FRICTION, .50)
RAD = math.pi/180000
PERIOD_NS = 10_000_000


class LocalAssist:
    """An observation window, then at most one second per excursion.

    Capture a fixed position from the first confirmed frame. No target tracking
    or recentering. A new excursion requires 0.5 s quiet near that reference.
    Rows are independent so the same code can run a batch in MuJoCo.
    """
    def __init__(self, n=1):
        self.torque = np.zeros((n,7))
        self.history = deque(maxlen=6)
        self.age = np.zeros(n,dtype=int)
        self.quiet = np.zeros(n,dtype=int)
        self.reset()

    def reset(self):
        self.history.clear()
        self.stamp = self.origin = None
        self.age.fill(0)
        self.quiet.fill(0)
        self.torque.fill(0.)

    def update(self, stamp, q, soft):
        q = np.asarray(q).reshape(self.torque.shape)
        if not np.isfinite(q).all() or (
                self.stamp is not None and stamp-self.stamp != PERIOD_NS):
            self.reset()
            return self.torque
        self.stamp = stamp
        if self.origin is None:
            self.origin = q.copy()
        self.history.append(q.copy())
        if len(self.history)<6:
            return self.torque
        delta = q-self.history[0]
        distance = np.linalg.norm(q-self.origin,axis=1)
        moving = ((np.linalg.norm(delta,axis=1)>8*RAD)
                  & (np.max(np.abs(delta),axis=1)>4.5*RAD))
        eligible = np.asarray(soft,dtype=bool) & (distance<.007)
        self.quiet = np.where(eligible & ~moving & (distance<.00025),self.quiet+1,0)
        self.age[self.quiet>=50] = 0
        self.age[~eligible] = 101
        self.age += ((self.age>0) | moving) & (self.age<=100)
        allowed = eligible & moving & (self.age<=100)
        speed = np.maximum(0,np.abs(delta)-2*RAD)/.05
        near = np.clip((.007-distance)/.004,0,1)
        desired = np.sign(delta)*np.tanh(speed/.003)*CAP*near[:,None]
        # Never keep assisting a stopped or reversing axis with the previous sign.
        self.torque[self.torque*desired<=0] = 0.
        self.torque[:] = .6*self.torque+.4*desired
        self.torque[~allowed] = 0.
        return self.torque

    def combine(self, gravity, limits, now_ns):
        # Final guard at the writer, including the intermediate 200 Hz frame.
        if (self.stamp is None or not -2_000_000<=now_ns-self.stamp<=20_000_000
                or len(gravity)!=7 or len(limits)!=7
                or not np.isfinite([gravity,limits,self.torque[0]]).all()
                or np.any(np.abs(self.torque[0])>CAP+1e-12)):
            return gravity
        bound = np.minimum(limits,16.)
        if np.any(np.abs(gravity)>=bound):
            return gravity
        return np.clip(gravity+self.torque[0],-bound,bound).tolist()
