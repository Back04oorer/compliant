"""V2.1 bridge between 100 Hz NEXT samples and the right MIT follower."""
from collections import deque
import math
import struct

import numpy as np

from .impedance import Recovery, SOFT

PERIOD_NS = 10_000_000
MAX_AGE_NS = 30_000_000
SAMPLE = struct.Struct('!q21d')  # kernel time, q, actual MIT command, NEXT residual
READY = b'NEXT V2.1'
GRU_READY = b'NEXT V3.0 GRU'
CAL_READY = b'NEXT V3.1 calibrated'
CAL_SAMPLE = struct.Struct('!q22dq')
CAL_REQUEST = struct.Struct('!q')
GRU_SAMPLE = struct.Struct('!q22d')  # same sample + load score
GRU_CLEAR = 12
GRU_LIMIT = .20
GRU_TIMEOUT = 200
KP = (8., 8., 8., 8., 6., 5., 3.)
KD = (.8, .8, .8, .7, .5, .4, .3)


def gains(ratio):
    if not SOFT <= ratio <= 1.:
        raise ValueError('V2.1 gain out of bounds')
    return ([round(x*ratio, 5) for x in KP], [round(x*math.sqrt(ratio), 3) for x in KD])


class FollowerGains:
    """Only a contiguous stream at a stationary, live target may raise KP."""
    def __init__(self, *, gru=False, calibrated=False):
        self.calibrated = calibrated
        self.gru = gru or calibrated
        self.frame = CAL_SAMPLE if calibrated else (GRU_SAMPLE if gru else SAMPLE)
        self.request = self.confirmed = 0
        self.score = None
        self.free = 0
        self.pending = False
        self.recovery = Recovery()
        self.ratio = SOFT
        self.reason = '等待 NEXT 预热和主臂'
        self.anchor = self.stamp = None
        self.now_ns = 0
        self.last_tick = None
        self.events = deque(maxlen=8)
        self.change_peak = 0.

    def diagnostics(self, now_ns):
        # Drained by the existing 2 Hz status print, no per-frame logging.
        events = ' / '.join(f'{stamp/1e9:.3f} {name}' for stamp, name in self.events)
        peak = self.change_peak
        self.events.clear()
        self.change_peak = 0.
        if self.gru and self.score is not None:
            detail = f'GRU 受力分数 {self.score:.3f} · 低分连续 {self.free}/{GRU_CLEAR}'
            events = f'{detail} · {events}' if events else detail
        return f'{now_ns/1e9:.3f} · 30 ms 残差变化峰值 {peak:.3f} N·m' + (f' · {events}' if events else '')

    def reset(self, reason):
        if self.anchor is not None or self.reason != reason:
            self.events.append((self.now_ns, reason))
        if self.anchor is not None:
            self.recovery = Recovery()
        self.anchor = self.stamp = None
        self.score = None
        self.free = 0
        self.pending = False
        self.request = self.confirmed = 0
        self.reason = reason

    def calibrate(self, peer, now_ns):
        # Accept a manual request only after 0.5 s of valid stable telemetry.
        if (not self.calibrated or self.confirmed or self.stamp is None
                or now_ns-self.stamp > MAX_AGE_NS or self.stamp-self.since < 500_000_000
                or self.ratio != SOFT or self.recovery.start is not None):
            return False
        try:
            peer.send(CAL_REQUEST.pack(now_ns))
        except OSError:
            return False
        self.request = now_ns
        self.reason = '正在校准'
        return True

    def tick(self, peer, positions, now_ns, monotonic_ns, enabled,
             disabled_reason='自适应回位暂停'):
        self.now_ns = now_ns
        # Never wait for the network or Torch on the arm thread.
        if self.last_tick is not None and monotonic_ns-self.last_tick > MAX_AGE_NS:
            self.reset('控制周期中断')
        self.last_tick = monotonic_ns
        if not enabled:
            self.reset(disabled_reason)
        elif self.anchor is not None and np.max(np.abs(self.anchor-positions)) > .001:
            self.reset('目标变化')
        try:
            for _ in range(4):
                try:
                    packet = peer.recv(self.frame.size+1)
                except BlockingIOError:
                    break
                if len(packet) != self.frame.size:
                    self.reset('NEXT 断开或预热')
                    break
                if enabled:
                    self._sample(packet, positions, now_ns)
        except OSError:
            self.reset('NEXT 通信中断')
        if self.stamp is not None and not -2_000_000 <= now_ns-self.stamp <= MAX_AGE_NS:
            self.reset('NEXT 超时')
        # Half the simulated 10 ms slew per 5 ms MIT frame. Never jump
        # straight to a delayed high gain after an interruption.
        requested = self.recovery.k if self.stamp is not None else SOFT
        self.ratio = min(self.ratio+.01, max(self.ratio-.02, requested))
        return gains(self.ratio)

    def _sample(self, packet, positions, now_ns):
        stamp, *values = self.frame.unpack(packet)
        if self.calibrated:
            token = values.pop()
        if self.gru:
            score = values.pop()
            if not 0. <= score <= 1.:
                self.reset('GRU 受力分数无效')
                return
        q, cmd, residual = np.asarray(values).reshape(3, 7)
        if not -2_000_000 <= now_ns-stamp <= MAX_AGE_NS:
            self.reset('NEXT 数据超时')
            return
        if not np.isfinite(values).all() or not np.isfinite(positions).all():
            self.reset('NEXT 数据无效')
            return
        if np.max(np.abs(cmd-positions)) > .001:
            self.reset('MIT 指令与主臂目标不一致')
            return
        if self.stamp is not None and stamp-self.stamp != PERIOD_NS:
            self.reset('NEXT 采样中断')
        if self.anchor is None:
            self.anchor = np.array(positions)
            self.since = stamp
        self.stamp = stamp
        if stamp-self.since < 500_000_000:
            self.reason = '等待目标稳定'
            return
        if self.calibrated:
            # A previous acknowledgement cannot re-arm after a control or telemetry reset.
            if not self.request or token != self.request:
                if self.confirmed:
                    self.reset('静态基线失效，请重新校准')
                elif self.request and (token == -self.request or stamp-self.request > 250_000_000):
                    self.request = 0
                    self.reason = '校准未通过，请静止后重新按 c'
                    self.events.append((stamp,self.reason))
                elif not self.request:
                    self.reason = '等待校准，确认无接触后输入 c 回车'
                return
            if not self.confirmed:
                self.confirmed = token
                self.events.append((stamp,'基线已锁定'))
        rec = self.recovery
        if self.gru:
            self.score = score
            self.free = min(GRU_CLEAR,self.free+1) if score < GRU_LIMIT else 0
            # A veto only extends the original observation. Never command a rise,
            # skip the existing checks, or interfere with a reduction in progress.
            if (rec.start is not None and rec.k == SOFT and rec.tick+1 > rec.quiet_until
                    and self.free < GRU_CLEAR):
                if rec.tick+1-rec.start > GRU_TIMEOUT:
                    rec._clear(rec.best)
                    self.events.append((stamp,'GRU 等待超时，取消增硬'))
                else:
                    if not self.pending:
                        self.events.append((stamp,f'GRU 暂缓增硬 {score:.3f}'))
                    self.pending = True
                    rec.quiet_until = rec.tick+1
        rec.update(q, cmd, residual)
        if self.pending and (rec.start is None or rec.k > SOFT):
            self.pending = False
        self.change_peak = max(self.change_peak, rec.change)
        if rec.event:
            detail = f'（30 ms 变化 {rec.change:.3f} N·m）' if rec.event.startswith('残差突变') else ''
            self.events.append((stamp, rec.event + detail))
        if rec.recheck_since is not None:
            self.reason = '降档复核'
        elif rec.k > SOFT:
            self.reason = '回位'
        elif self.pending:
            self.reason = 'GRU 暂缓增硬'
        elif rec.start is not None:
            self.reason = '观察回程'
        elif rec.evidence >= 3:
            self.reason = '已检测受推，等待回程'
        else:
            self.reason = '柔顺就绪'
