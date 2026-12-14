"""One recent, receive-only snapshot of the NERO V112 follower, in SI units."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math
import socket
import struct
import threading
import time

JOINT_IDS = (0x2A5, 0x2A6, 0x2A7, 0x2A9)
DRIVE_IDS = range(0x261, 0x268)
REQUIRED = {*JOINT_IDS, *DRIVE_IDS, 0x2A1, 0x2A8}
FRAME = struct.Struct("=IB3x8s")
J2_MIT_CMD = 0x15B
J6_MIT_CMD = 0x15F
J6_MOTOR_STATE = 0x256
JS_TARGETS = (0x155, 0x156, 0x157, 0x170)
MIT_TARGETS = tuple(range(0x15A, 0x161))
COMMAND_IDS = {0x151, *JS_TARGETS, *MIT_TARGETS}


class CommandStream:
    """Distinguish the two V112 MIT-submode packet formats on the follower bus."""
    def __init__(self, js_percent=3):
        self.js_percent = js_percent
        self.times = {}
        self.js_mode_time = float("-inf")

    def observe(self, ident, data, stamp):
        if ident == 0x151:
            # Match the expected speed byte as well as the CAN and motion modes.
            self.js_mode_time = stamp if data[:4] == bytes((1, 1, self.js_percent, 0xad)) else float("-inf")
        else:
            self.times[ident] = stamp

    def mode(self, now):
        missing = float("-inf")
        js = [self.times.get(i, missing) for i in JS_TARGETS]
        mit = [self.times.get(i, missing) for i in MIT_TARGETS]
        if min(*js, self.js_mode_time) > max(now-.045, max(mit)):
            return "js"
        if min(mit) > max(now-.045, max(js), self.js_mode_time):
            return "mit"
        return "unconfirmed"


@dataclass
class Feedback:
    q: list
    qd: list
    width: float
    effort: float
    ready: bool
    stamp: float
    j2_mit_target: float | None = None
    j6_mit_target: float | None = None
    j6_current_abs_a: float | None = None
    js_ready: bool = False
    mode_detail: str = ""
    reported_motion: int | None = None
    joint_stamp: float | None = None


def snapshot(interface, *, observe_j2_command=False, observe_homing_commands=False):
    # Open a fresh filtered socket so queued frames from before a GPU stall cannot be used.
    frames, first, velocity = {}, {}, {}
    targets = {}
    j6_current = None
    watched = REQUIRED | {J2_MIT_CMD} if observe_j2_command else REQUIRED
    if observe_homing_commands:
        watched = REQUIRED | {J2_MIT_CMD, J6_MIT_CMD, J6_MOTOR_STATE}
    stream = CommandStream()
    watched = watched | COMMAND_IDS
    start = time.monotonic()
    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                       b"".join(struct.pack("=II", i, 0xC00007FF) for i in watched))
        bus.bind((interface,))
        while len(frames) < len(REQUIRED) or len(velocity) < len(JOINT_IDS):
            remaining = start + .12 - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("右从臂 CAN 反馈不完整")
            bus.settimeout(remaining)
            ident, size, data = FRAME.unpack(bus.recv(FRAME.size))
            if size != 8:
                continue
            now = time.monotonic()
            if ident in COMMAND_IDS:
                stream.observe(ident, data, now)
                if ident not in (J2_MIT_CMD, J6_MIT_CMD):
                    continue
            if ident == J6_MOTOR_STATE:
                j6_current = abs(int.from_bytes(data[2:4], "big", signed=True)) / 1000
                continue
            if ident in (J2_MIT_CMD, J6_MIT_CMD):
                # NERO V112 inherits the V111 MIT position encoding.
                targets[ident] = int.from_bytes(data[:2], "big") * (25.0 / 65535) - 12.5
                continue
            frames[ident] = data
            if ident in JOINT_IDS:
                raw = struct.unpack(">ii", data)[:1 if ident == 0x2A9 else 2]
                before, then = first.setdefault(ident, (raw, now))
                if now - then >= .025:
                    velocity[ident] = [(b-a)/(now-then) for a, b in zip(before, raw)]
    return _decode(frames, velocity, start, targets, j6_current, stream.mode(time.monotonic()))


def _decode(frames, velocity, start, targets, j6_current, stream_mode):
    factor = math.pi / 180000
    q = [x*factor for i in JOINT_IDS for x in struct.unpack(">ii", frames[i])[:1 if i == 0x2A9 else 2]]
    qd = [x*factor for i in JOINT_IDS for x in velocity[i]]
    width, effort, grip, mode = struct.unpack(">ihBB", frames[0x2A8])
    ctrl, status, motion, teach, _, _, errors = struct.unpack(">6BH", frames[0x2A1])
    drives = [frames[i][5] for i in DRIVE_IDS]
    if status or errors or teach or mode or grip & 0xBF or any(x & 0xBF for x in drives):
        raise ValueError(f"异常反馈 arm={status}/{errors} teach={teach} gripper={grip}/{mode} drives={drives}")
    if not 0 <= width <= 100000:
        raise ValueError(f"夹爪开度超出 0–100 mm: {width/1000:.2f} mm")
    enabled = ctrl == 1 and all(x == 64 for x in drives) and grip == 64
    # V112 reports 1 on entry to JS, then can report 6 during the JS stream.
    # A 6 alone cannot distinguish JS targets from per-joint impedance holds.
    return Feedback(q, qd, width/1e6, effort/1000, enabled and motion == 6 and stream_mode == "mit", start,
                    targets.get(J2_MIT_CMD), targets.get(J6_MIT_CMD), j6_current,
                    js_ready=enabled and motion in (1, 6) and stream_mode == "js",
                    reported_motion=motion,
                    mode_detail=f"ctrl=0x{ctrl:02x} motion=0x{motion:02x} stream={stream_mode} "
                                f"drives={[hex(x) for x in drives]} grip=0x{grip:02x}")

class JointTimeline:
    """Time-align independent encoder and width packets to a camera frame."""
    def __init__(self):
        self.samples = {i: deque(maxlen=128) for i in (*JOINT_IDS, 0x2A8)}
        self.changed = threading.Condition()

    def append(self, ident, stamp, values):
        with self.changed:
            series = self.samples[ident]
            if series and stamp <= series[-1][0]:
                return
            series.append((stamp, values))
            self.changed.notify_all()

    def at(self, stamp, timeout=.015):
        # A color frame can arrive just before the next encoder sample. Wait
        # only on the vision thread. Do not extrapolate or reuse a stale pose.
        with self.changed:
            ready = self.changed.wait_for(
                lambda: all(s and s[-1][0] >= stamp for s in self.samples.values()), timeout)
            if not ready:
                raise ValueError("图像时刻尚无对应的 CAN 反馈")
            values = []
            for series in self.samples.values():
                if stamp < series[0][0]:
                    raise ValueError("图像时间早于 CAN 记录")
                i = bisect_left(series, (stamp,))
                end, right = series[i]
                if end == stamp:
                    values.extend(right)
                    continue
                start, left = series[i-1]
                if end-start > .15:
                    raise ValueError("图像时刻的 CAN 反馈中断")
                fraction = (stamp-start)/(end-start)
                values.extend(a+(b-a)*fraction for a, b in zip(left, right))
        return [x*math.pi/180000 for x in values[:7]], values[7]/1e6


class LiveFeedback:
    """Latest complete CAN state. Kernel timestamps keep a delayed reader from reviving stale frames."""

    def __init__(self, interface, *, js_percent=3, timeline=None):
        self.timeline = timeline
        self.js_percent = js_percent
        self.interface = interface
        self.state = self.error = None
        self.closed = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self._listen, name="student-can", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join()

    def read(self):
        if self.error:
            raise RuntimeError(str(self.error))
        state = self.state
        if state is None:
            raise ValueError("等待新鲜完整的七轴 CAN 反馈")
        age = time.monotonic() - state.stamp
        if not 0 <= age <= .15:
            raise ValueError(f"CAN 关节反馈时间戳超出范围（{age*1000:.0f} ms，允许 0–150 ms）")
        return state

    def _listen(self):
        frames, stamps, velocity = {}, {}, {}
        stream = CommandStream(self.js_percent)
        history = {i: deque() for i in JOINT_IDS}
        ts_opt = getattr(socket, "SO_TIMESTAMPNS", 35)  # Linux x86_64
        try:
            with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
                bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                               b"".join(struct.pack("=II", i, 0xC00007FF) for i in REQUIRED | COMMAND_IDS))
                bus.setsockopt(socket.SOL_SOCKET, ts_opt, 1)
                bus.bind((self.interface,))
                bus.settimeout(.12)
                last = 0.
                while not self.closed.is_set():
                    raw, ancillary, _, _ = bus.recvmsg(FRAME.size, socket.CMSG_SPACE(16))
                    ts = next(data for level, kind, data in ancillary
                              if level == socket.SOL_SOCKET and kind == ts_opt)
                    sec, ns = struct.unpack("@ll", ts)
                    age = time.time()-(sec+ns*1e-9)
                    if not -.002 <= age <= .12:
                        self.state = None
                        continue
                    t = time.monotonic()-max(0., age)
                    ident, size, data = FRAME.unpack(raw)
                    if size != 8:
                        continue
                    if ident in COMMAND_IDS:
                        stream.observe(ident, data, t)
                        continue
                    frames[ident], stamps[ident] = data, t
                    if ident in history:
                        values = struct.unpack(">ii", data)[:1 if ident == JOINT_IDS[-1] else 2]
                        if self.timeline is not None:
                            self.timeline.append(ident, t, values)
                        samples = history[ident]
                        samples.append((t, values))
                        while len(samples) > 1 and samples[1][0] <= t-.025:
                            samples.popleft()
                        dt = t-samples[0][0]
                        if .02 <= dt <= .12:
                            velocity[ident] = [(b-a)/dt for a,b in zip(samples[0][1], values)]
                        else:
                            velocity.pop(ident, None)
                    elif self.timeline is not None and ident == 0x2A8:
                        width, = struct.unpack(">i", data[:4])
                        if 0 <= width <= 100000:
                            self.timeline.append(ident, t, (width,))
                    if (t-last >= .004 and len(stamps) == len(REQUIRED) and len(velocity) == 4
                            and t-min(stamps.values()) < .12):
                        state = _decode(frames, velocity, min(stamps.values()), {}, None, stream.mode(t))
                        state.joint_stamp = min(stamps[i] for i in JOINT_IDS)
                        self.state = state
                        last = t
        except Exception as exc:
            self.error = exc
