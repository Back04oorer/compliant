"""Time the NEXT demonstrations from accepted samples. No robot interface here."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

# Offsets in the 30 s simulated motion, after the 8 s menu introduction.
MOVES = (
    (0, "左右平移", "慢慢移向一侧，再换向回中。"),
    (7, "上下抬放", "先抬高，再放低，留出桌面间隙。"),
    (14, "画圈转腕", "在空中画个小圈，轻轻转动手腕。"),
    (22, "模拟抓取", "空中下探、抬起，再换个位置。"),
)
TIPS = ("先从小幅动作开始", "换一个起点", "换一个高度", "平稳地改变快慢", "换个方向重复")
LOOP = 3000  # 30 seconds at 100 Hz


def cue(samples, complete=False):
    # Between moves, hold the last frame of the action just recorded.
    if complete and samples:
        samples -= 1
    cycle, offset = divmod(samples, LOOP)
    i = max(j for j, step in enumerate(MOVES) if step[0]*100 <= offset)
    start, name, hint = MOVES[i]
    end, next_name, _ = MOVES[(i+1) % len(MOVES)]
    length = ((end or 30)-start)*100
    done = length if complete else offset-start*100
    return dict(index=i, name=name, hint=hint, following=next_name, lap=cycle+1,
                end=cycle*LOOP+start*100+length,
                tip=TIPS[cycle % len(TIPS)], remaining=(length-done+99)//100,
                fraction=done/length, frame=200+offset//4)


def status_line(samples, complete=False):
    step = cue(samples, complete)
    if complete:
        return (f"第 {step['lap']} 轮 · {step['name']}已完成，录制已暂停"
                f" · 按 R 开始{step['following']}，Q 保存退出")
    return (f"第 {step['lap']} 轮 · {step['name']} 还剩 {step['remaining']} 秒"
            f" · 接下来 {step['following']} · {step['tip']}")


def accepted(log):
    if log is None:
        return 0
    # Short interrupted episodes are discarded by Recording._flush.
    from .stream import HISTORY
    pending = len(log.pending)
    return log.count + (pending if log.episode is not None or pending >= HISTORY else 0)


class Guide:
    """Isolate GUI and video decoding from CAN. A slow viewer can skip display frames."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.sock = self.proc = None
        self.next_report = 0.
        self.last_state = None

    def __enter__(self):
        if not self.enabled:
            return self
        if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
                or os.getenv("QT_QPA_PLATFORM") == "offscreen"):
            print("无图形桌面，终端将显示动作和倒计时。")
            return self
        env = os.environ.copy()
        for k in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "QT_PLUGIN_PATH",
                  "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
            env.pop(k, None)
        self.sock, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.sock.setblocking(False)
        with child:
            try:
                self.proc = subprocess.Popen(
                    ["/usr/bin/python3", "-B", str(Path(__file__).with_name("guide_window.py")),
                     str(child.fileno())], pass_fds=(child.fileno(),), env=env,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as exc:
                self._fallback(exc)
        return self

    def _fallback(self, exc):
        if self.sock:
            self.sock.close()
            self.sock = None
        print(f"示范窗口不可用，继续显示终端提示（{exc}）", file=sys.stderr)

    def key(self):
        if self.sock is not None:
            try:
                msg = self.sock.recv(8)
                if msg in (b"q", b"r"):
                    return msg
                if not msg:
                    self._fallback("窗口已断开")
            except BlockingIOError:
                pass
            except OSError as exc:
                self._fallback(exc)
        return None

    def show(self, now, samples, mode, state, hz, recorded=None):
        if self.sock is None or (now < self.next_report and state == self.last_state):
            return
        try:
            self.sock.send(json.dumps([samples, mode, state, hz, recorded]).encode())
            self.last_state = state
            self.next_report = now+.034
        except BlockingIOError:
            pass
        except OSError as exc:
            self._fallback(exc)

    def __exit__(self, *_):
        if self.sock:
            self.sock.close()
        if self.proc:
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
