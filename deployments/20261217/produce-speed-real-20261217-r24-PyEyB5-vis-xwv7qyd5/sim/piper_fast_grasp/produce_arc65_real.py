"""R7 low arc. Share the r6 operator protocol and all of its axis checks."""

import numpy as np

from .produce_arc65 import LowArc
from .produce_side import NAMES, Side
from .produce_side_real import LiveSide


class LiveArc(LowArc, LiveSide):
    """Use LowArc actions with LiveSide read, next_target and execute."""

    def __init__(self, theta):
        # LiveSide's initializer only accepts the r6 head. The additional two
        # XY rows and five pose rows feed the same eight action channels.
        if theta.shape != (len(NAMES), 20, 8) or not np.isfinite(theta).all():
            raise ValueError("r7 低弧线权重缺失或格式错误")
        Side.__init__(self, theta)
        self.axis_peak = np.zeros(7)
