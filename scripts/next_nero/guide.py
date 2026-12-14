"""Loop a single move before recording, then follow the recorded samples."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

# Start time in the silent 25 fps demonstration, cue, instruction, focus joints.
MOVES = (
    (0, "底座转向", "带动底座，向两侧缓慢扫过。", (1,)),
    (10, "上臂旋转", "转动上臂，让前臂向两侧摆动。", (3,)),
    (20, "前臂旋转", "沿前臂长轴转动，再反向转回。", (5,)),
    (30, "手腕摆动", "左右摆腕，配合轻微俯仰。", (6, 7)),
    (40, "远近伸收", "向远处伸展，再抬高收回。", (2, 4)),
    (50, "斜向换侧", "从一侧低处斜移到另一侧高处。", (1, 2, 4)),
    (60, "左右平移", "慢慢移向一侧，再换向回中。", (1, 3)),
    (67, "上下抬放", "先抬高，再放低，留出桌面间隙。", (2, 4)),
    (74, "画圈转腕", "在空中画个小圈，轻轻转动手腕。", (5, 6, 7)),
    (82, "模拟抓取", "空中下探、抬起，再换个位置。", (2, 4, 7)),
)
TIPS = ("先从小幅动作开始", "换一个起点", "换一个高度", "平稳地改变快慢", "换个方向重复")
VIDEO_SECONDS = 90
REPEATS = 2  # Play the same clip twice per recorded move, at its original speed.
LOOP = VIDEO_SECONDS * 100 * REPEATS
REHEARSAL = {"waiting", "ready", "pause", "complete", "armed", "armed_missing"}


def cue(samples, complete=False, *, preview=False):
    # A completion message refers to the previous action at a boundary.
    if complete and samples:
        samples -= 1
    repeats = 1 if preview else REPEATS
    loop = VIDEO_SECONDS*100 if preview else LOOP
    cycle, offset = divmod(samples, loop)
    i = max(j for j, step in enumerate(MOVES) if step[0]*100*repeats <= offset)
    start, name, hint, focus = MOVES[i]
    end, next_name, _, _ = MOVES[(i+1) % len(MOVES)]
    clip = ((end or VIDEO_SECONDS)-start)*100
    length = clip*repeats
    begin = start*100*repeats
    repeat, within = divmod(offset-begin, clip)
    done = length if complete else offset-begin
    return dict(index=i, name=name, hint=hint, following=next_name, lap=cycle+1, focus=focus,
                start=cycle*loop+begin, end=cycle*loop+begin+length,
                tip=TIPS[cycle % len(TIPS)], remaining=(length-done+99)//100,
                fraction=done/length, repeat=repeat+1, repeats=repeats,
                first_frame=start*25, clip_frames=clip//4, frame=start*25+within//4)


class DemoClock:
    """Drive only the video in the viewer. Arming must not restart the preview."""

    def __init__(self):
        self.start = None

    def frame(self, now, samples, state):
        step = cue(samples, preview=state.startswith("preview"))
        if state not in REHEARSAL:
            self.start = None
            return step["frame"]
        if self.start != step["start"]:
            self.start = step["start"]
            self.since = now
        return step["first_frame"] + int((now-self.since)*25) % step["clip_frames"]


def status_line(samples, complete=False, *, preview=False):
    step = cue(samples, complete, preview=preview)
    if complete:
        return (f"第 {step['lap']} 轮 · {step['name']}已完成，录制已暂停"
                f" · 按 R 准备{step['following']}，Q 保存退出")
    focus = ' '.join(f"J{j}" for j in step['focus'])
    return (f"第 {step['lap']} 轮 · {step['name']}（{focus}）还剩 {step['remaining']} 秒"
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

    def show(self, now, samples, mode, state, hz, recorded=None, spans=None):
        if self.sock is None or (now < self.next_report and state == self.last_state):
            return
        try:
            packet = [samples, mode, state, hz, recorded, spans.snapshot() if spans else None]
            self.sock.send(json.dumps(packet).encode())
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
