"""One explicitly confirmed, fixed reference per stationary target."""
from collections import deque
import numpy as np

from .impedance_link import PERIOD_NS


class CalibratedObserver:
    def __init__(self, model=None):
        if model is None:
            from .release_gru import LoadObserver, WEIGHTS
            path = WEIGHTS.parents[1]/'nero_release_v31_01/best.pt'
            model = LoadObserver(path, 'e5711c66c5da9eb74ec89781603319fb4f03b95fd4170cf48292fe99d83a123f')
        self.model = model
        self.rows = deque(maxlen=50)
        self.reset()

    def reset(self):
        self.rows.clear()
        self.token = 0
        self.last = self.anchor = None
        self.model.reset()

    def stable(self):
        if len(self.rows) < self.rows.maxlen:
            return False
        q, cmd, tau = np.stack(self.rows,axis=1)
        return (np.linalg.norm(np.ptp(q,axis=0)) <= .001
                and np.ptp(cmd,axis=0).max() <= .001
                and np.linalg.norm(np.ptp(tau,axis=0)) <= .70)

    def update(self, stamp, values, request=0):
        q, _, cmd, tau = values[:4]
        if not np.isfinite(values[:4]).all():
            self.reset()
            return 1.
        if (self.last is None or stamp-self.last != PERIOD_NS
                or np.abs(cmd-self.anchor).max() > .001):
            self.reset()
            self.anchor = cmd.copy()
        self.last = stamp
        self.rows.append((q.copy(),cmd.copy(),tau.copy()))
        if request:
            self.model.reset()
            self.token = -request
            if -30_000_000 <= stamp-request <= 60_000_000 and self.stable():
                pos, target, motor = np.median(self.rows,axis=0)
                self.model.neutral = pos
                self.model.reference = motor
                self.model.stamp = stamp
                self.model.target = self.anchor = target
                self.token = request
                print(f'V3.1 基线已锁定 · {stamp/1e9:.3f} · 关节静差 {np.linalg.norm(pos-target):.5f} rad',
                      flush=True)
            else:
                print('V3.1 校准未通过，空载、无接触且主从臂静止后再输入 c 回车。',flush=True)
            # The calibration interval is never also an inference window.
            return 1.
        if self.token <= 0:
            return 1.
        return self.model.update(stamp, values)
