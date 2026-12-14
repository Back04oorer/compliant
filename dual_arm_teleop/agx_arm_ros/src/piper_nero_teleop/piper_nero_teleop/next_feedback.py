"""Right leader only. Local, nonblocking NEXT input, without Torch or ROS dependencies."""
import math
import os
import socket
import struct
import time


# One sample per packet: one-shot key, kernel timestamp, follower q and residual (J1..J7).
SAMPLE = struct.Struct("!cQ14f")
PERIOD_NS = 10_000_000
TIMEOUT_NS = 50_000_000
LIMIT_NM = 0.35  # NEXT contribution after per-joint gain, excluding gravity
SETTLE_NS = 300_000_000


def address(interface):
    return f"\0nero.next.v1.{os.getuid()}.{interface}"


def same_user(peer):
    creds = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    return struct.unpack("3i", creds)[1] == os.getuid()


def difference(a, b):
    return max(abs(x-y) for x, y in zip(a, b))


class FeedbackBridge:
    """The leader owns the selection. Never re-arm after a gap or reconnect."""

    def __init__(self, interface):
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self.listener.bind(address(interface))
            self.listener.listen(1)
            self.listener.setblocking(False)
        except OSError:
            self.listener.close()
            raise
        self.peer = None
        self.last_poll = self.next_accept = 0
        self.weight = 0.
        self.residual = (0.,) * 7
        self._disarm()

    def _disarm(self):
        self.active = False
        self.stamp = self.received = 0
        self.anchor = None
        self.ready = False

    def _disconnect(self):
        self._disarm()
        if self.peer is not None:
            self.peer.close()
            self.peer = None

    def close(self):
        self._disconnect()
        self.listener.close()

    def _accept(self, now):
        if now < self.next_accept:
            return
        self.next_accept = now + 100_000_000
        try:
            peer, _ = self.listener.accept()
        except BlockingIOError:
            return
        try:
            peer.setblocking(False)
            if self.peer is None and same_user(peer):
                peer.send(b"OK")
                self.peer = peer
        finally:
            if peer is not self.peer:
                peer.close()

    def _sample(self, packet, now, wall, leader, follower, valid):
        if packet == b"A":  # warming up or no complete observation
            self._disarm()
            return
        key, stamp, *values = SAMPLE.unpack(packet)
        q, residual = values[:7], values[7:]
        if (not valid or key not in (b"-", b"a", b"b")
                or not 0 <= wall-stamp <= TIMEOUT_NS
                or len(leader) != 7 or len(follower) != 7
                or not all(math.isfinite(x) for x in (*values, *leader, *follower))
                or max(map(abs, residual)) > 18.
                or difference(q, follower) > .12):
            self._disarm()
            return
        if self.stamp and stamp - self.stamp != PERIOD_NS:
            self._disarm()
            return
        pose = tuple(leader) + tuple(q)
        if self.anchor is None or difference(self.anchor, pose) > .012:
            self.anchor, self.since = pose, now
        self.ready = now-self.since >= SETTLE_NS
        if key == b"a":
            self.active = False
        elif key == b"b" and self.ready and self.weight == 0.:
            self.active = True
        # Freeze the outgoing estimate during fade-out. No old sample on re-arm.
        if self.active or self.weight == 0.:
            if not self.stamp:
                self.residual = tuple(residual)
            else:
                self.residual = tuple(x + .25*(y-x) for x, y in zip(self.residual, residual))
        self.stamp, self.received = stamp, now

    def _status(self):
        if self.active:
            return b"B" if self.weight >= 1. else b"AB"
        if self.weight > 0.:
            return b"BA"
        if not self.stamp:
            return b"WAIT"
        return b"READY" if self.ready else b"A"

    def poll(self, leader, follower, valid):
        now = time.monotonic_ns()
        dt = min(.01, (now-self.last_poll)*1e-9)
        self.last_poll = now
        if not valid:
            self._disarm()
            self.weight = 0.  # never bypass the original feedback and gravity gates
        try:
            self._accept(now)
            if self.peer is not None:
                wall = time.time_ns()
                if self.stamp and (now-self.received > TIMEOUT_NS
                                   or not 0 <= wall-self.stamp <= TIMEOUT_NS):
                    self._disarm()
                # Bounded work even if the sender overruns the control loop.
                for _ in range(4):
                    try:
                        packet = self.peer.recv(SAMPLE.size+1)
                    except BlockingIOError:
                        break
                    if not packet:
                        self._disconnect()
                        break
                    self._sample(packet, now, wall, leader, follower, valid)
                    self.peer.send(self._status())
        except (OSError, struct.error):
            self._disconnect()
        if self.active:
            self.weight = min(1., self.weight + dt/.5)
        else:
            self.weight = max(0., self.weight - dt/.15)
        if self.weight:
            return self.weight, self.residual
        return None
