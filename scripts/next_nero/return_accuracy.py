"""Passive NERO return test. No ROS, actuator commands or control-loop hooks."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from .stream import Decoder, MIT_TARGETS, PERIOD, listen

OUTPUT = Path("runs/nero_next/mit/return_tests")
STABLE = 50
CMD_TOL = .001  # rad, same target tolerance as V2.1
PUSH_MM = 2.


class Jaw:
    """The MuJoCo jaw_center site is 129 mm along gripper_base Z."""
    def __init__(self):
        from .weights import Geometry, pin
        self.pin = pin
        self.g = Geometry([0., 0., 129.])

    def __call__(self, q):
        g = self.g
        self.pin.framesForwardKinematics(g.model, g.data, g.configuration(q))
        return g.data.oMf[g.frame].act(g.point)*1000


class GainDecoder(Decoder):
    """Read J1 MIT KP from the same completed seven-command set as Decoder."""
    def feed(self, stamp, ident, raw):
        if ident == MIT_TARGETS[0]:
            self.pending_kp = (((raw[3] & 15) << 8) | raw[4])*500/4095
        previous = self.command
        row = super().feed(stamp, ident, raw)
        if self.command is not None and self.command is not previous:
            self.kp = self.pending_kp
        return row

    def _sample(self, tick):
        row = super()._sample(tick)
        return (*row, self.kp) if row is not None else None


def summary(records):
    good = [r for r in records if r['valid']]
    result = dict(total=len(records), valid=len(good), rejected=len(records)-len(good))
    # Keep the paired comparison on complete trials, plus a separate 2 s
    # cohort when a later disturbance invalidated only the 5 s observation.
    early = [r['error2_mm'] for r in records if r.get('valid2', r['valid'])]
    result['valid2'] = len(early)
    if early:
        result['median2_mm'] = float(np.median(early))
    if good:
        for key in ('peak_mm', 'error2_mm', 'error5_mm', 'target5_mm'):
            values = [r[key] for r in good]
            result[key] = dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)))
    return result


def describe(s):
    line = f"回位统计 · 有效 {s['valid']} 轮 · 排除 {s['rejected']} 轮"
    if s['valid']:
        line += (f" · 中位偏差 2 s {s['error2_mm']['median']:.2f} mm"
                 f" / 5 s {s['error5_mm']['median']:.2f} mm · 5 s P95 {s['error5_mm']['p95']:.2f} mm")
    if s.get('valid2', 0) > s['valid']:
        line += f" · 单独统计 2 s 有效 {s['valid2']} 轮，中位 {s['median2_mm']:.2f} mm"
    return line


class GainTrace:
    """Passive MIT history even when the independent 2 mm test never arms."""
    def __init__(self, report=print, capacity=18000):
        self.rows = deque(maxlen=capacity)
        self.report = report
        self.peak = None

    def feed(self, stamp, values, kp):
        if self.rows and stamp-self.rows[-1][0] != PERIOD:
            self.peak = None
        self.rows.append((stamp, values[:4].copy(), kp))
        if kp <= 2.9:
            if self.peak:
                self.report(f'已回到柔顺档 · 本次 J1 KP 指令峰值 {self.peak:.2f}')
            self.peak = 0.
        elif self.peak is not None and kp > 3.2:
            if not self.peak:
                self.report(f'检测到增硬 · J1 KP 指令 {kp:.2f}')
            self.peak = max(self.peak, kp)

    def save(self, folder):
        if not self.rows:
            return
        stamps, values, gains = zip(*self.rows)
        q, velocity, cmd, motor = np.stack(values, axis=1)
        np.savez(folder/'recent.npz', stamp_ns=np.asarray(stamps, dtype=np.int64),
                 q_rad=q, velocity_rad_s=velocity, cmd_rad=cmd, motor_nm=motor, kp_j1=gains)


class Meter:
    """Timing is inferred from a sustained return, never from KP or an assumed push schedule."""
    def __init__(self, folder, jaw, report=print):
        self.folder, self.jaw, self.report = folder, jaw, report
        self.records = []
        self.last = None
        self.reset()

    def reset(self):
        self.window = deque(maxlen=STABLE)
        self.origin = None
        self.trial = None
        self.outward = self.returning = self.again = self.large = 0

    def reject(self, reason):
        if self.trial is not None:
            self.finish(reason)
        else:
            self.reset()

    def flag(self, stamp, reason):
        r = self.trial
        if 'flag_ns' in r:
            return
        r.update(flag_ns=stamp, flag_reason=reason)
        if stamp <= r['release_est_ns']+2_000_000_000:
            r['valid2'] = False
        self.report(f"回位 #{r['id']} · {reason}，继续记录到 5 s，受影响的测量点仅供参考")

    def finish(self, reason=''):
        r = self.trial
        reason = '、'.join(filter(None, (r.get('flag_reason'), reason)))
        r.update(valid=not reason, reason=reason, end_ns=self.last)
        self.records.append(r)
        np.savez(self.folder/f"trial_{r['id']:04d}.npz",
                 stamp_ns=np.array([x[0] for x in self.trace], dtype=np.int64),
                 q_rad=np.stack([x[1] for x in self.trace]), cmd_rad=np.stack([x[2] for x in self.trace]),
                 xyz_mm=np.stack([x[3] for x in self.trace]), kp_j1=np.array([x[4] for x in self.trace]),
                 velocity_rad_s=np.stack([x[5] for x in self.trace]),
                 motor_nm=np.stack([x[6] for x in self.trace]))
        with (self.folder/'trials.jsonl').open('a') as out:
            out.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n')
        s = summary(self.records)
        tmp = self.folder/'summary.tmp'
        tmp.write_text(json.dumps(s, indent=2, allow_nan=False)+'\n')
        tmp.replace(self.folder/'summary.json')
        if reason:
            points = ' '.join(f"{t} s {r[f'error{t}_mm']:.2f} mm" for t in (2, 5) if f'error{t}_mm' in r)
            self.report(f"回位 #{r['id']} · 未计入完整统计 · {reason} · 已采集 {points or '不足 2 s'}")
        else:
            gain = '观察到增硬' if r['max_kp_j1'] > 3.2 else '未观察到增硬'
            self.report(f"回位 #{r['id']} · 最大让位 {r['peak_mm']:.2f} mm · 估计松手后 "
                        f"2 s {r['error2_mm']:.2f} mm / 5 s {r['error5_mm']:.2f} mm · {gain}")
        self.report(describe(s))
        self.reset()

    def feed(self, stamp, q, cmd, kp, velocity=None, motor=None):
        if not np.isfinite([q, cmd]).all() or not np.isfinite(kp):
            self.reject('数据无效')
            return
        if self.last is not None and not 0 < stamp-self.last <= 3*PERIOD:
            self.reject('采样中断')
        self.last = stamp
        kp = float(kp)
        xyz = self.jaw(q)
        row = (stamp, q.copy(), cmd.copy(), xyz.copy(), kp,
               velocity.copy() if velocity is not None else np.full(7, np.nan),
               motor.copy() if motor is not None else np.full(7, np.nan))
        if self.origin is not None and np.max(np.abs(cmd-self.target)) > CMD_TOL:
            if self.trial is not None and 'release_est_ns' in self.trial:
                self.flag(stamp, '主臂目标变化')
            else:
                self.reject('主臂目标变化')
        if self.origin is None:
            if kp > 3.2:
                self.window.clear()
                return
            self.window.append(row)
            if len(self.window) < STABLE:
                return
            commands = np.stack([x[2] for x in self.window])
            points = np.stack([x[3] for x in self.window])
            if np.ptp(commands, axis=0).max() > CMD_TOL or np.linalg.norm(np.ptp(points, axis=0)) > .6:
                return
            self.origin = np.median(points, axis=0)
            self.target = np.median(commands, axis=0)
            self.target_xyz = self.jaw(self.target)
            return

        dist = float(np.linalg.norm(xyz-self.origin))
        if self.trial is None:
            self.window.append(row)
            if dist < PUSH_MM:
                self.outward = 0
                # Update the rest point only while the arm is stationary.
                if dist < .45 and kp < 3.2:
                    self.origin = np.median([x[3] for x in self.window], axis=0)
                return
            self.outward += 1
            if self.outward < 3:
                return
            self.trace = list(self.window)
            onset = self.trace[-3:]
            peak = max(onset, key=lambda x: np.linalg.norm(x[3]-self.origin))
            self.last_peak = peak[0]
            self.trial = dict(id=len(self.records)+1, start_ns=onset[0][0],
                              origin_mm=self.origin.tolist(), target_mm=self.target_xyz.tolist(),
                              peak_mm=float(np.linalg.norm(peak[3]-self.origin)),
                              max_kp_j1=max(x[4] for x in onset))
            self.report(f"回位 #{self.trial['id']} · 检测到让位，等待回程")
        else:
            self.trace.append(row)
        r = self.trial
        r['max_kp_j1'] = max(r['max_kp_j1'], kp)
        if 'release_est_ns' not in r:
            if stamp-r['start_ns'] > 15_000_000_000:
                self.reject('15 秒内未识别回程')
                return
            r['peak_mm'] = max(r['peak_mm'], dist)
            if dist >= r['peak_mm']-.10:
                self.last_peak = stamp
            # Timestamp the last near-peak sample, not the end of confirmation.
            retreat = r['peak_mm']-dist
            self.returning = self.returning+1 if retreat >= max(.35, .025*r['peak_mm']) else 0
            if self.returning < 5:
                return
            r['release_est_ns'] = self.last_peak
            self.best = dist
        self.best = min(self.best, dist)
        # Never cut off the raw trace just because it rebounded. Scale the
        # exclusion band for long travel, bounded to 1.2–4 mm.
        excursion = dist-self.best
        band = min(4., max(1.2, .02*r['peak_mm']))
        r['rebound_mm'] = max(r.get('rebound_mm', 0.), excursion)
        self.again = self.again+1 if excursion > 1.2 else 0
        self.large = self.large+1 if excursion > band else 0
        if self.again == 4:
            r.setdefault('rebound_ns', self.trace[-4][0])
        if self.large == 4:
            self.flag(self.trace[-4][0], '回程中再次偏离，可能再推或反弹')
        for seconds in (2, 5):
            key = f'error{seconds}_mm'
            due = r['release_est_ns']+seconds*1_000_000_000
            if key in r or stamp < due:
                continue
            # With a very slow retreat the confirmation itself may arrive late.
            sample = min(self.trace, key=lambda x: abs(x[0]-due))
            if abs(sample[0]-due) > 2*PERIOD:
                self.reject('测量点缺失')
                return
            offset = sample[3]-self.origin
            r[key] = float(np.linalg.norm(offset))
            r[f'offset{seconds}_mm'] = offset.tolist()
            r[f'target{seconds}_mm'] = float(np.linalg.norm(sample[3]-self.target_xyz))
            r[f'kp_j1_{seconds}s'] = sample[4]
            if seconds == 2:
                r['valid2'] = 'flag_ns' not in r or r['flag_ns'] > due
                note = '' if r['valid2'] else '（仅供参考）'
                self.report(f"回位 #{r['id']} · 估计松手后 2 s 偏差 {r[key]:.2f} mm{note} · 等待 5 s")
            else:
                self.finish()


def watch(folder, pid):
    from can_by_serial import resolve_can
    binding = os.environ['NERO_RIGHT_FOLLOWER_CAN']
    iface = resolve_can(binding[7:]) if binding.startswith('serial:') else binding
    if not iface:
        raise RuntimeError('无法解析右从臂接口')
    meter = Meter(folder, Jaw())
    trace = GainTrace()
    parent = os.getppid()
    # Some preview Python builds omit pidfd_open. A procfs directory
    # descriptor stays tied to this process even if its PID gets reused.
    try:
        follower = os.open(f'/proc/{pid}', os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        print('从臂进程已结束。')
        return
    print(f'回位测量 · {folder} · 请先静止 1 秒，松手后保持目标不动至少 6 秒。')
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    last_notice = time.monotonic()
    decoder = GainDecoder()
    try:
        for row in listen(iface, decoder):
            if os.getppid() != parent or not os.access('stat', os.F_OK, dir_fd=follower):
                break
            if row is None:
                meter.reject('反馈中断')
                if time.monotonic()-last_notice >= 10:
                    print(f'回位测量等待数据 · {decoder.reason}')
                    last_notice = time.monotonic()
                continue
            last_notice = time.monotonic()
            stamp, values, kp = row
            trace.feed(stamp, values, kp)
            meter.feed(stamp, values[0], values[2], kp, values[1], values[3])
    except KeyboardInterrupt:
        pass
    finally:
        os.close(follower)
        meter.reject('测量结束，观察窗口未完成')
        print(describe(summary(meter.records)))
        try:
            trace.save(folder)
        except OSError as exc:
            print(f'最近轨迹未保存 · {exc}')


def latest():
    folders = sorted(p for p in OUTPUT.glob('20*') if p.is_dir())
    if not folders:
        print('暂无回位记录。')
        return
    folder = folders[-1]
    info = folder/'controller.txt'
    profile = info.read_text(errors='replace').splitlines() if info.exists() else []
    print(f"最近一次 {profile[0] if profile else 'V2.1'} 回位测量 · {folder}")
    if len(profile) > 1:
        print(f'从臂诊断日志 · {profile[1]}')
    if (folder/'events.log').exists():
        lines = (folder/'events.log').read_text(errors='replace').splitlines()
        for line in [x for x in lines if not x.startswith('回位统计')][-8:]:
            print(line)
    if (folder/'summary.json').exists():
        print(describe(json.loads((folder/'summary.json').read_text())))
    else:
        print('尚无完整回合。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', type=int)
    parser.add_argument('--folder', type=Path)
    args = parser.parse_args()
    if args.watch and args.folder:
        watch(args.folder.resolve(), args.watch)
    else:
        latest()
