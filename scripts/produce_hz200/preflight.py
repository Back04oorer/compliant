"""Only imported by the device-free r20 package preflight."""

from collections import deque
from contextlib import contextmanager
from unittest.mock import patch

from sim.piper_fast_grasp import produce_recovery_real, produce_speed_real
from sim.piper_fast_grasp.produce_refeed_check import RefeedBench

from .runtime import HZ, PERIOD


class Simulated(RefeedBench):
    running = False
    command = None

    def __init__(self, limits):
        super().__init__(limits)
        self.serial = 0
        self.samples = deque(maxlen=3)
        # Kd from the 28-episode fit. Keep 1 ms validation on all substeps.
        self.table.m.actuator_biasprm[:7, 2] *= [1.05, 1.0, 0.95, 1.05, 1.05, 1.05, 1.0]

    def clock(self):
        self.serial += 1
        return 100 + self.table.d.time + self.serial * 1e-9

    @contextmanager
    def virtual_time(self):
        with (
            patch.object(produce_speed_real, "monotonic", self.clock),
            patch.object(produce_recovery_real, "monotonic", self.clock),
        ):
            yield

    def read(self):
        state = self.samples[0] if self.running else super().read()
        state.stamp = self.clock()
        state.joint_stamp = state.stamp - (0.010 if self.running else 0)
        return state

    def drive(self, ms):
        if self.running:
            # Separate physical response delays, independent of encoder age.
            self.table.d.ctrl[:7] = self.previous[:7] if ms < 4 else self.command[:7]
            w = (self.previous if ms < 3 else self.command)[7] / 2
            self.table.d.ctrl[7:] = [w, -w]

    def __call__(self, op, **request):
        if op == "start":
            if request["control_hz"] != HZ or request["phase"] != "run":
                raise ValueError("r20 需要 200 Hz RUN")
            self.command = super().__call__(op, **request)
            self.samples.clear()
            for _ in range(3):
                self.samples.append(super().read())
            self.running = True
            return self.command
        if op == "target":
            self.previous, self.command = self.command, request["target"]
            ack = self.clock()
            before = self.table.d.time
            reply = super().__call__(op, **request)
            if abs(self.table.d.time - before - PERIOD) > 1e-9:
                raise RuntimeError("仿真步长与策略不一致")
            self.samples.append(super().read())
            reply["ack"] = ack
            return reply
        self.running = False
        return super().__call__(op, **request)
