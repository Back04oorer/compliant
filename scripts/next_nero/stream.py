"""Passive V112 follower telemetry. No CAN commands, ROS publishers or SDK drivers."""
from collections import Counter, deque
import math
import socket
import struct
import time

import numpy as np

from student_feedback import COMMAND_IDS, FRAME, JOINT_IDS, JS_TARGETS, MIT_TARGETS

MOTOR_IDS = tuple(range(0x251, 0x258))
WATCH = set(JOINT_IDS) | set(MOTOR_IDS) | COMMAND_IDS
# Same signed A -> joint N m conversion as pyAgxArm msgs/nero/default/feedback/arm_feedback_high_spd.py.
GAIN = np.array([1.6540046234412886, 1.6549424877215086, 2.101634469945503,
                 2.0986548798072384, *([2.6357843505164102] * 3)]) / [.35, .35, .5, .5, 1.5, 1.5, 1.61]
RAD = math.pi / 180000
PERIOD = 10_000_000  # ns, 100 Hz
HISTORY = 50
FIELDS = ("joint_pos", "joint_vel", "joint_cmd", "measured_joint_torque")
SCHEMA = "nero_v112_next_100hz_v1"


class MotionStart:
    """Keep a short, contiguous lead-in after R, until the follower moves."""

    def __init__(self):
        self.rows = deque(maxlen=21)  # At most 200 ms between first and last sample.
        self.moving = 0

    def feed(self, row):
        if row is None or (self.rows and row[0]-self.rows[-1][0] != PERIOD):
            self.rows.clear()
            self.moving = 0
        if row is None:
            return None
        self.rows.append(row)
        if len(self.rows) < 3:
            return None
        # Compare measured angles only. Neither a target change nor one glitch
        # should start a take. Keep the onset while confirming three samples.
        baseline = np.median([self.rows[i][1][0] for i in range(3)], axis=0)
        delta = row[1][0] - baseline
        self.moving = self.moving + 1 if np.max(np.abs(delta)) >= math.radians(.1) else 0
        return tuple(self.rows) if self.moving >= 3 else None


def angles(frames, ids):
    raw = [x for i in ids for x in struct.unpack(">ii", frames[i])]
    return np.asarray(raw[:7]) * RAD


class Decoder:
    """Resample completed command sets and recent feedback on a common causal grid."""

    def __init__(self, mode):
        self.received = Counter()
        self.mode = mode
        self.cmd_ids = MIT_TARGETS if mode == "mit" else JS_TARGETS
        self.required = (*JOINT_IDS, *MOTOR_IDS, *self.cmd_ids)
        self.reset()

    def reset(self):
        self.stamps, self.frames = {}, {}
        self.command = None
        self.pending = {}
        self.js_stamp = None
        self.next_tick = self.last = None
        self.history = deque(maxlen=3)
        self.reason = "等待完整的关节角、电流和目标帧"

    def feed(self, stamp, ident, raw):
        self.received[ident] += 1
        if self.last is not None:
            # Kernel RX and local TX echoes can arrive slightly out of timestamp order.
            if self.last-2_000_000 <= stamp < self.last:
                stamp = self.last
            elif stamp < self.last or stamp-self.last > 3*PERIOD:
                self.reset()
        self.last = stamp
        row = None
        if self.next_tick is None:
            self.next_tick = stamp + PERIOD
        if stamp >= self.next_tick:
            if stamp-self.next_tick >= PERIOD:
                self.history.clear()
                self.next_tick = stamp
            row = self._sample(self.next_tick)
            self.next_tick += PERIOD
        if ident == 0x151:
            is_js = raw[:2] == b"\x01\x01" and raw[3] == 0xad
            if is_js != (self.mode == "js"):
                self._invalidate()
            elif is_js:
                self.js_stamp = stamp
        elif ident in self.cmd_ids:
            # Never assemble a target across command cycles or across modes.
            if ident == self.cmd_ids[0]:
                self.pending = {}
            if self.cmd_ids[0] in self.pending or ident == self.cmd_ids[0]:
                self.pending[ident] = (stamp, raw)
            if len(self.pending) == len(self.cmd_ids):
                times = [self.pending[i][0] for i in self.cmd_ids]
                if max(times)-min(times) < PERIOD:
                    frames = {i: self.pending[i][1] for i in self.cmd_ids}
                    if self.mode == "mit":
                        self.command = np.array([int.from_bytes(frames[i][:2], "big")
                                                 for i in self.cmd_ids]) * (25/65535) - 12.5
                    else:
                        self.command = angles(frames, self.cmd_ids)
                    self.stamps.update(zip(self.cmd_ids, times))
                self.pending = {}
        elif ident in COMMAND_IDS:
            self._invalidate()
        else:
            self.frames[ident], self.stamps[ident] = raw, stamp
        return row

    def source_rates(self, elapsed):
        groups = (JOINT_IDS, MOTOR_IDS, self.cmd_ids)
        rates = tuple(min(self.received[i] for i in group)/elapsed for group in groups)
        self.received.clear()
        return rates

    def _invalidate(self):
        self.command = self.js_stamp = None
        self.pending.clear()
        self.history.clear()
        self.reason = f"未检测到 {self.mode.upper()} 模式的完整目标"

    def _sample(self, tick):
        stale = [i for i in self.required if tick-self.stamps.get(i, -10**18) > 2*PERIOD]
        if stale:
            self.reason = "缺失或超过 20 ms  " + " ".join(hex(i) for i in stale)
        elif self.command is None or (self.mode == "js" and
                                      (self.js_stamp is None or tick-self.js_stamp > 45_000_000)):
            self.reason = f"等待 {self.mode.upper()} 目标及模式确认"
        else:
            q = angles(self.frames, JOINT_IDS)
            self.history.append(q)
            if len(self.history) < 3:
                self.reason = "等待差分速度"
                return None
            # Same causal 20 ms difference at collection and inference, not SDK velocity.
            vel = (q-self.history[0]) / (2*PERIOD*1e-9)
            amps = np.array([struct.unpack_from(">h", self.frames[i], 2)[0]
                             for i in MOTOR_IDS]) * .001
            self.reason = ""
            return tick, np.stack([q, vel, self.command, amps*GAIN, amps]).astype(np.float32)
        self.history.clear()
        return None


def listen(interface, decoder):
    """Yield (timestamp, channels) or a heartbeat for UI on a silent/incomplete bus."""
    opt = getattr(socket, "SO_TIMESTAMPNS", 35)  # Linux x86_64
    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        # CAN_ERR_FLAG in a SocketCAN mask selects error frames only.
        mask = socket.CAN_SFF_MASK | socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG
        filters = b"".join(struct.pack("=II", i, mask) for i in WATCH)
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        bus.setsockopt(socket.SOL_SOCKET, opt, 1)
        bus.bind((interface,))
        bus.settimeout(.1)
        pulse = time.monotonic()
        while True:
            try:
                frame, aux, _, _ = bus.recvmsg(FRAME.size, socket.CMSG_SPACE(16))
            except socket.timeout:
                decoder.reset()
                decoder.reason = "没有收到反馈，请检查接口和从臂数据流"
                yield None
                continue
            ident, size, raw = FRAME.unpack(frame)
            ts = next((b for level, key, b in aux if level == socket.SOL_SOCKET and key == opt), None)
            if ts is None:
                raise RuntimeError("缺少内核 CAN 时间戳")
            sec, ns = struct.unpack("@ll", ts)
            stamp = sec*10**9 + ns
            if size != 8 or not -2_000_000 <= time.time_ns()-stamp <= 100_000_000:
                decoder.reset()
                decoder.reason = "CAN 反馈无效或滞后"
                row = None
            else:
                row = decoder.feed(stamp, ident, raw)
            now = time.monotonic()
            if row is not None or now-pulse >= .1:
                pulse = now
                yield row
