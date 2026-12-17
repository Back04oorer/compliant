"""Simulation-only return to a stationary target. No communication with the arm."""
from collections import deque
import math

import numpy as np


SOFT = .35
RAMP = 50  # 100 Hz samples
HOLD = 150
OBSERVE = 50  # Watch for another push before increasing stiffness.
OUTWARD = .0004  # rad, increase in the norm of the joint tracking error
VERSION = 'v2.1'


def smooth(u):
    u = min(1., max(0., u))
    return u*u*(3 - 2*u)


class Recovery:
    """Use measured motion and a change in NEXT residual, never the push schedule."""

    def __init__(self, observe=OBSERVE):
        self.observe = observe
        self.residuals = deque(maxlen=4)
        self.target = None
        self.tick = 0
        self.k = SOFT
        self._clear()

    def _clear(self, minimum=math.inf):
        self.residuals.clear()
        self.peak = self.evidence = self.confirm = 0
        self.minimum = minimum
        self.outward_ticks = 0
        self.last_edge = -100
        self.start = None
        self.best = math.inf
        self.bias = None

    def update(self, q, cmd, residual):
        """One synchronous 10 ms sample. Return next interval's KP fraction."""
        self.tick += 1
        if residual is None or not np.isfinite([q, cmd, residual]).all():
            self._clear()
            self.target = None
            self.k = max(SOFT, self.k - .04)
            return self.k
        if self.target is None or np.max(np.abs(cmd - self.target)) > .001:
            self._clear()
            self.target = cmd.copy()
        err = np.linalg.norm(q - cmd)
        self.residuals.append(residual.copy())
        change = (np.linalg.norm(residual - self.residuals[0])
                  if len(self.residuals) == 4 else 0.)
        if self.start is not None:
            elapsed = self.tick - self.start
            self.best = min(self.best, err)
            # A renewed outward deflection cancels recovery. This cannot detect
            # every contact, in particular a push aligned with the return.
            # A drop in load alone is insufficient. Require measurable
            # travel back toward the reference during the observation period.
            stalled = self.observe and elapsed == 0 and err > .94*self.peak
            if elapsed >= 2*RAMP + HOLD:
                self._clear(err)
            elif stalled or change > .34 or err > self.best + OUTWARD:
                # An interrupted ramp may already be seeing the next push.
                # A cancelled observation hasn't consumed the original push.
                self._clear(self.best if self.k > SOFT else self.minimum)
            else:
                u = min(elapsed, 2*RAMP + HOLD - elapsed) / RAMP
                self.k = SOFT + (1-SOFT)*smooth(u)
                return self.k
        # With motor noise, residual edges persist while the arm is still
        # returning. Require a fresh excursion even if the error stays large.
        self.minimum = min(self.minimum, err)
        if self.outward_ticks < 3:
            self.outward_ticks = self.outward_ticks + 1 if err > self.minimum + OUTWARD else 0
        if self.k > SOFT:
            self.k = max(SOFT, self.k - .04)
            return self.k
        if self.bias is None:
            self.bias = residual.copy()
        if change > .04:
            self.last_edge = self.tick
        if err < .003:
            self.bias += .05*(residual-self.bias)
            self.peak = self.evidence = self.confirm = 0
        self.peak = max(self.peak, err)
        if self.outward_ticks == 3 and err > .004 and np.linalg.norm(residual-self.bias) > .09:
            self.evidence = min(3, self.evidence + 1)
        returning = self.peak - err > max(.00013, .006*self.peak)
        if self.evidence >= 3 and returning and self.tick-self.last_edge <= 18:
            self.confirm += 1
            if self.confirm == 9:
                self.start = self.tick + self.observe
                self.best = err
        else:
            self.confirm = 0
        return self.k
