"""V2.1 stationary target recovery. Pure calculations, no hardware interfaces."""
from collections import deque
import math

import numpy as np


SOFT = .35
RAMP = 50  # 100 Hz samples
HOLD = 150
OBSERVE = 50  # Watch for another push before increasing stiffness.
OUTWARD = .0004  # rad, increase in the norm of the joint tracking error
# Debounce only a small reversal *before* the first gain increase.
OUTWARD_FRAMES = 3
CLEAR_FRAMES = 5
LARGE_REVERSAL = .002  # rad
RESIDUAL_STEP = .34  # N·m over 30 ms
RECHECK_TRAVEL = .002  # rad of additional return after a ramp interruption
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
        self.change = 0.
        self.k = SOFT
        self._clear()

    def _clear(self, minimum=math.inf):
        self.residuals.clear()
        self.peak = self.evidence = self.confirm = 0
        self.minimum = minimum
        self.outward_ticks = 0
        self.reversal_ticks = 0
        self.last_edge = -100
        self.start = None
        self.quiet_until = None
        self.retry_error = None
        self.last_errors = deque(maxlen=4)
        self.ramp_load = None
        self.recheck_since = None
        self.retried = False
        self.settled = None
        self.event = ''
        self.best = self.raw_best = math.inf
        self.bias = None

    def _recheck(self, err, residual):
        """Slew down immediately. Allow one fresh ramp only after settling at SOFT."""
        self.k = max(SOFT, self.k - .04)
        self.best = min(self.best, err)
        if err > self.best + OUTWARD:
            self._clear(self.best)
            self.event = '再次外偏'
        elif self.tick - self.recheck_since >= 2 * self.observe:
            self._clear(self.best)
            self.event = '增硬复核超时'
        elif (self.k > SOFT or self.change > RESIDUAL_STEP
              or err > min(self.interrupted_error - RECHECK_TRAVEL, .5 * self.peak)
              or np.linalg.norm(residual) > self.ramp_load + RESIDUAL_STEP):
            self.settled = None
        elif self.settled is None:
            self.settled = (self.tick, err, residual.copy())
        else:
            since, initial, reference = self.settled
            # Reject accumulated drift even when every individual step is small.
            if (abs(initial - err) > OUTWARD
                    or np.linalg.norm(residual - reference) > RESIDUAL_STEP):
                self.settled = None
            elif self.tick - since >= self.observe:
                self.start = self.quiet_until = self.tick
                self.recheck_since = None
                self.retry_error = None
                self.retried = True
                self.event = '柔顺复核通过'
        return self.k

    def update(self, q, cmd, residual):
        """One synchronous 10 ms sample. Return next interval's KP fraction."""
        self.tick += 1
        self.change = 0.  # Per-sample diagnostic survives a state reset on this tick.
        self.event = ''
        if residual is None or not np.isfinite([q, cmd, residual]).all():
            self._clear()
            self.target = None
            self.k = max(SOFT, self.k - .04)
            return self.k
        if self.target is None or np.max(np.abs(cmd - self.target)) > .001:
            self._clear()
            self.target = cmd.copy()
        err = np.linalg.norm(q - cmd)
        self.last_errors.append(err)
        self.residuals.append(residual.copy())
        change = (np.linalg.norm(residual - self.residuals[0])
                  if len(self.residuals) == 4 else 0.)
        self.change = change
        if self.recheck_since is not None:
            return self._recheck(err, residual)
        if self.start is not None:
            elapsed = self.tick - self.quiet_until
            # Do not let a one-sample dip set a false minimum while soft.
            # After the ramp starts retain the immediate raw-sample exit.
            candidate = max(err, self.last_errors[-2]) if self.k == SOFT else err
            self.best = min(self.best, candidate)
            self.raw_best = min(self.raw_best, err)
            large = err >= self.raw_best + LARGE_REVERSAL
            # A renewed outward deflection cancels recovery. This cannot detect
            # every contact, in particular a push aligned with the return.
            # A drop in load alone is insufficient. Require measurable
            # travel back toward the reference during the observation period.
            stalled = self.observe and elapsed == 0 and err > .94*self.peak
            outward = large or err > self.best + OUTWARD
            retrying = self.retry_error is not None and elapsed < 0
            if (outward and not self.retried and self.k == SOFT and self.observe and
                    self.tick < self.start+self.observe and not large
                    and (change <= RESIDUAL_STEP or retrying)):
                self.reversal_ticks += 1
                if self.reversal_ticks < OUTWARD_FRAMES:
                    # No gain increase while resolving a possible repush.
                    # During a fast return, a torque transient must still
                    # restart the full quiet window, never shorten it.
                    wait = self.observe if change > RESIDUAL_STEP else CLEAR_FRAMES
                    self.quiet_until = max(self.quiet_until, self.tick + wait)
                    self.event = '小幅外偏，保持柔顺观察'
                    return self.k
            if not outward:
                self.reversal_ticks = 0
            # A fast unloaded return can itself cause large NEXT transients.
            # Only while still soft and moving inward, restart the full quiet
            # period instead of losing the original peak and bias. No extension
            # past two extra observation windows, even under continuous noise.
            if (change > RESIDUAL_STEP and self.tick < self.start + self.observe and elapsed < 0 and not outward and
                    (self.retry_error is not None or
                     self.last_errors[0]-err > max(OUTWARD, .006*self.peak))):
                if self.retry_error is None:
                    self.retry_error = err
                    self.event = '快速回程，重新观察'
                self.quiet_until = self.tick + self.observe
                return self.k
            if self.retry_error is not None and elapsed == 0:
                # A retry requires substantial return, including further travel
                # since the transient. A plateau or partial release is insufficient.
                stalled = stalled or err > min(.5*self.peak, .94*self.retry_error)
            if elapsed >= 2*RAMP + HOLD:
                self._clear(err)
                self.event = '回位完成'
            elif stalled or change > RESIDUAL_STEP or outward:
                # A transient always cuts gain on this sample. Only a first
                # rising ramp with measurable inward speed can be reconsidered.
                if (not outward and not stalled and not self.retried and self.observe
                        and self.k > SOFT and 0 < elapsed < RAMP
                        and err < self.last_errors[-2] and self.last_errors[0] - err > OUTWARD):
                    self.recheck_since = self.tick
                    self.interrupted_error = err
                    self.start = None
                    self.event = '残差突变，降档复核'
                    return self._recheck(err, residual)
                # An interrupted ramp may already be seeing the next push.
                # A cancelled observation hasn't consumed the original push.
                self._clear(self.best if self.k > SOFT else self.minimum)
                self.event = '再次外偏' if outward else ('回程不足' if stalled else '残差突变')
            else:
                u = min(elapsed, 2*RAMP + HOLD - elapsed) / RAMP
                self.k = SOFT + (1-SOFT)*smooth(u)
                if elapsed == 1:
                    self.ramp_load = np.linalg.norm(residual)
                    self.event = '重新增硬' if self.retried else '开始增硬'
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
                self.start = self.quiet_until = self.tick + self.observe
                self.event = '确认回程，观察中'
                self.raw_best = err
                self.best = max(err, self.last_errors[-2]) if self.observe else err
        else:
            self.confirm = 0
        return self.k
