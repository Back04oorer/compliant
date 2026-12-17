"""Offline r19 dual-rate actor. Never speed up a generator or a retry clock."""

from copy import copy
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from sim.piper_fast_grasp.produce_side import SPEED, Side


class DualRate:
    # In both arms the physics runner asks for an actuator update every 5 ms.
    # None reproduces a zero-order hold on 100 Hz commands.
    settings = None

    def begin(self, selection, seed):
        super().begin(selection, seed)
        if not hasattr(self, "inner_data"):
            self.inner_data = mj.MjData(self.m)
        self.secondary = False
        self.prev_raw = np.zeros(7)
        self.last_cmd = np.asarray(seed, dtype=float)
        self.queue = seed[7]
        self.applied = []
        self.latency = []
        self.servo_samples = []
        self.core_stamp = 0.0
        self.shadow = None

    def velocity_input(self, current, previous):
        self.core_stamp = perf_counter_ns()
        if self.secondary:
            # Causal midpoint estimator. The sensor window is still 25 ms.
            self.raw_peak = max(self.raw_peak, np.max(abs(current) / SPEED))
            if self.settings is None:
                return current
            vel = current + np.clip(1.6 * (current - self.prev_raw), -0.60, 0.60)
            self.guard_peak = max(self.guard_peak, np.max(abs(vel) / SPEED))
            return vel
        out = super().velocity_input(current, self.prev_raw)
        self.prev_raw = current.copy()
        return out

    def pd_target(self, phase, q, gap):
        if self.settings is not None:
            # Snapshot the input to the r19 residual stack, before phase clocks
            # and memories advance. A private kinematics buffer receives the
            # fresh observation. The generator itself is never advanced here.
            self.shadow = None
            actor = copy(self)
            actor.d = self.inner_data
            self.shadow = (actor, np.array(q), self.d.qpos[self.pos].copy())
        return super().pd_target(phase, q, gap)

    def refresh(self, state, phase, gap):
        actor, q, anchor = self.shadow
        self.shadow = None
        d = actor.d
        d.qpos[self.pos] = state.q
        d.qvel[self.vel] = state.qd
        d.qpos[self.fingers] = [state.width / 2, -state.width / 2]
        mj.mj_forward(self.m, d)
        _, rebase = self.settings
        desired = q + rebase * (state.q - anchor)
        return super(DualRate, actor).pd_target(phase, desired, gap)

    def next_target(self, state):
        if not self.secondary:
            cmd = super().next_target(state)
            if cmd is None:
                return None
            phase, raw, gap = cmd
            self.primary = (phase, np.asarray(raw), gap)
        phase, current, gap = self.primary
        out = current.copy()
        if self.settings is not None:
            if self.secondary:
                out[:7] = self.refresh(state, phase, gap)
            else:
                alpha, _ = self.settings
                if alpha:
                    request = current[:7] + alpha * (self.last_cmd[:7] - current[:7])
                    out[:7] = Side.pd_target(self, phase, request, gap)
                out[7] = (current[7] + self.last_cmd[7]) * 0.5
        self.latency.append((perf_counter_ns() - self.core_stamp) * 1e-6)
        self.servo_samples.append(
            (self.sample_stamp, state.q.copy(), state.qd.copy(), state.width)
        )
        self.applied.append(out)
        self.last_cmd = out
        self.secondary = not self.secondary
        # Bench already delays jaw by one 5 ms interval. Add the other 5 ms
        # here to retain r19's 10 ms physical actuator delay in both arms.
        sent = out.copy()
        sent[7], self.queue = self.queue, out[7]
        return phase, sent, gap
