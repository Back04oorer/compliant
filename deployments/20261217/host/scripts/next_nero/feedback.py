"""Interactive right-leader A/B panel. The separate 'monitor' command remains read-only."""
import hashlib
import os
from pathlib import Path
import select
import socket
import sys
import time

from can_by_serial import resolve_can
from piper_nero_teleop.next_feedback import SAMPLE, address, same_user
from .cli import keyboard
from .pipeline import Monitor, profile
from .stream import Decoder, HISTORY, listen


# Training a new model must not silently change the closed-loop experiment.
RUN = Path("runs/nero_next/mit/models/20261214_123312_171086/nero_single_20261214_123321")
MANIFEST = Path("config/baselines/legion.sha256")
STATUS = {
    b"WAIT": "A 原版 · 等待连续 MIT 数据和主从臂反馈",
    b"A": "A 原版 · 主从臂保持静止后可切换",
    b"READY": "A 原版 · 就绪，B 50% / L 低档",
    b"AB": "A → B NEXT 50% 切入中",
    b"AL": "A → L NEXT 低档切入中",
    b"B": "B NEXT 50% · 按 A 返回原版",
    b"CAP": "B NEXT 50% · 反馈已限幅 · 按 A 返回原版",
    b"L": "L NEXT 低档 · 按 A 返回原版",
    b"BA": "NEXT → A 退回中",
}


def load_feedback_model(binding):
    entries = (line.split(maxsplit=1) for line in MANIFEST.read_text().splitlines() if line)
    expected = {Path(path): digest for digest, path in entries}
    for name in ("config.yaml", "model.pt", "normalization.npz"):
        path = RUN/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(path):
            raise ValueError(f"对比模型 {name} 校验失败")
    return Monitor(RUN, profile("mit", binding))


def angle_note(masks):
    parts = []
    for arm, mask in zip(("主臂", "从臂"), masks):
        joints = "/".join(f"J{i+1}" for i in range(7) if mask & (1 << i))
        if joints:
            parts.append(f"{arm} {joints}")
    return " · " + "、".join(parts) + " 超出 SDK 角度范围" if parts else ""


def panel(peer, fd, rows, monitor):
    print("A 原版  |  B NEXT 50%  |  L NEXT 低档  |  Q 退回原版并退出对比")
    print("B 力反馈更强。空载、无接触并扶稳主臂，等就绪再按键。换档先按 A，断流后需重新选择。")
    status = b"WAIT"
    masks = b""
    last_reply = time.monotonic()
    last_display = 0.
    last_select = -1.
    for row in rows:
        now = time.monotonic()
        while select.select([peer], [], [], 0)[0]:
            reply = peer.recv(16)
            status, masks = reply[:-2], reply[-2:]
            if status not in STATUS:
                raise RuntimeError("主臂已断开或状态异常")
            last_reply = now
        if now-last_reply > .5:
            raise RuntimeError("未收到主臂反馈确认，关闭对比")
        key = b"-"
        if select.select([fd], [], [], 0)[0]:
            pressed = os.read(fd, 64).lower()
            if not pressed or b"q" in pressed:
                return
            if b"a" in pressed:
                key = b"a"
            elif pressed in (b"b", b"l"):
                if status == b"READY" and now-last_select > .8:
                    key = pressed
                last_select = now
        residual = monitor.update(*row) if row is not None else None
        if residual is None:
            peer.sendall(b"A")
        else:
            stamp, values = row
            peer.sendall(SAMPLE.pack(key, stamp, *values[0], *residual))
        if now-last_display > .1:
            last_display = now
            if row is None:
                detail = " · 等待右从臂数据"
            elif residual is None:
                detail = f" · 预热 {len(monitor.buffer.rows)}/{HISTORY}"
            else:
                detail = f" · 样本延迟 {(time.time_ns()-stamp)/1e6:.1f} ms"
            print("\r\033[K" + STATUS[status] + angle_note(masks) + detail, end="", flush=True)


def main():
    if len(sys.argv) != 1 or not sys.stdin.isatty():
        raise ValueError("请在独立交互终端运行 ./scripts/nero_next feedback")
    binding = os.environ["NERO_RIGHT_FOLLOWER_CAN"]
    interface = resolve_can(binding[7:]) if binding.startswith("serial:") else binding
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
        peer.settimeout(1.)
        try:
            peer.connect(address(interface))
        except ConnectionRefusedError as exc:
            raise RuntimeError(
                "未连接到力反馈对比接口。0 无力反馈模式不提供该接口，遥操作和自动测回位无需选 2。"
                "仅需对比时，先退出原主臂，选 1 启动右主臂，再从另一终端选 2。"
            ) from exc
        if not same_user(peer) or peer.recv(16) != b"OK":
            raise RuntimeError("主臂拒绝连接，请检查是否已打开对比终端")
        print(f"右主臂 · 从臂 {interface} · 加载 MIT 模型 {RUN.name}")
        monitor = load_feedback_model(binding)
        peer.setblocking(False)
        with keyboard() as fd:
            panel(peer, fd, listen(interface, Decoder("mit")), monitor)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"\n对比未运行，{exc}")
    print("\n已关闭对比，主臂端自动退回 A。")
