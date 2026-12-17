"""Operator-triggered side toss using the measured r5 start/ack/hold protocol."""

import numpy as np

from .produce_side import CENTERS, NAMES, SPEED, Side
from .produce_side_limits import check_position, check_speed
from .produce_speed_real import Measured


class LiveSide(Side):
    def __init__(self, theta):
        if (
            theta.shape != (len(NAMES), len(CENTERS) + 3, 8)
            or not np.isfinite(theta).all()
        ):
            raise ValueError("横抛权重缺失或格式错误")
        super().__init__(theta)
        self.axis_peak = np.zeros(7)

    def read_checked(self, read):
        state = super().read_checked(read)
        check_speed(state.qd, "实测")
        check_position(state.q, "实测", self.limits)
        np.maximum(self.axis_peak, np.abs(state.qd), out=self.axis_peak)
        return state

    def next_target(self, state):
        check_speed(state.qd, "估计")
        result = super().next_target(state)
        if result is None:
            # Side completes 34 open ticks or raises. No partial follow-through.
            self.timing["horizon_hold"] = False
        else:
            check_position(result[1][:7], "指令", self.limits)
        return result

    def execute(self, lock, read, rpc, frame_time, stop, *, pace=True):
        self.axis_peak.fill(0)
        report = Measured.execute(self, lock, read, rpc, frame_time, stop, pace=pace)
        if report is not None:
            report.update(
                axis_peak_rad_s=self.axis_peak.round(3).tolist(),
                max_speed_fraction=float(max(self.axis_peak / SPEED)),
            )
        return report
