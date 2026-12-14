"""Describe measured joint excursions without counting repositioning between takes."""
import h5py
import numpy as np

from .stream import HISTORY, PERIOD
from .pipeline import inspect_file


class JointRanges:
    def __init__(self):
        self.previous = None
        self.n = 0
        self.widest = np.zeros(7)

    def add(self, stamp, q):
        if self.previous is None or stamp-self.previous != PERIOD:
            self.low, self.high = q.copy(), q.copy()
            self.n = 0
        else:
            np.minimum(self.low, q, out=self.low)
            np.maximum(self.high, q, out=self.high)
        self.n += 1
        self.previous = stamp
        if self.n >= HISTORY:
            np.maximum(self.widest, self.high-self.low, out=self.widest)

    def pause(self):
        self.previous = None
        if self.n < HISTORY:
            self.n = 0

    def snapshot(self):
        current = self.high-self.low if self.n else np.zeros(7)
        return np.round(np.rad2deg([current, self.widest]), 1).tolist()


def summary(files, metadata):
    """Return joint angles and largest continuous excursion in degrees."""
    low, high, widest = np.full(7, np.inf), np.full(7, -np.inf), np.zeros(7)
    n, episodes = 0, 0
    for path in files:
        inspect_file(path, metadata)
        with h5py.File(path, "r") as h5:
            for ep in h5.values():
                q = ep["joint_pos/data"][:]
                low = np.minimum(low, q.min(0))
                high = np.maximum(high, q.max(0))
                widest = np.maximum(widest, np.ptp(q, axis=0))
                n += len(q)
                episodes += 1
    if not n:
        raise ValueError("没有已保存的有效片段")
    return n, episodes, np.rad2deg([low, high, widest])


def report(files, metadata):
    n, episodes, angles = summary(files, metadata)
    print(f"右从臂 · {len(files)} 份记录 · {episodes} 段 · {n/100:.1f} 秒")
    print("关节    最小角度    最大角度    单段最大跨度")
    for i, (low, high, widest) in enumerate(angles.T, start=1):
        print(f" J{i}     {low:7.2f}°    {high:7.2f}°       {widest:7.2f}°")
    print("单段跨度仅统计连续录制中的角度变化。请按现场空间调整，不追求关节极限。")
