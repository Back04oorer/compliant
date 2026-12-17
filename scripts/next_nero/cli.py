"""Read-only NEXT for the configured right follower."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import select
import signal
import sys
import termios
import time
import tty

import numpy as np

from can_by_serial import resolve_can
from .guide import Guide, LOOP, REPEATS, accepted, cue, status_line
from .ranges import JointRanges, report as report_ranges
from .stream import Decoder, HISTORY, MODE, MotionStart, listen
from .pipeline import Monitor, Recording, profile, train_model


@contextmanager
def keyboard():
    if not sys.stdin.isatty():
        yield None
        return
    saved = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        yield sys.stdin.fileno()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)


def numbers(values):
    return " ".join(f"{v:+.3f}" for v in values)


def keypress(fd, guide):
    key = guide.key()
    if key is not None:
        return key
    if fd is not None and select.select([fd], [], [], 0)[0]:
        return os.read(fd, 1).lower()
    return None


def preview(args):
    print("离线示范 · 不连接 CAN，不录制。r 暂停或继续，q 返回。")
    start = prev = time.monotonic()
    elapsed, running, last = 0., True, -1
    with keyboard() as fd, Guide(not args.text) as guide:
        while True:
            now = time.monotonic()
            if args.seconds and now-start >= args.seconds:
                return
            key = keypress(fd, guide)
            if key in (b"q", b"\x04", b""):
                return
            if running:
                elapsed += now-prev
            prev = now
            if key == b"r":
                running = not running
                last = -1
            n = int(elapsed*100)
            guide.show(now, n, MODE, "preview" if running else "preview_pause", 0)
            if n//100 != last:
                print("预览" if running else "已暂停", status_line(n, preview=True))
                last = n//100
            time.sleep(.04)


def model_directory(args, root):
    if args.run is not None:
        return args.run
    files = sorted((root/"models").glob("*/nero_single_*/validation.json"))
    if not files:
        raise ValueError("没有已训练的 MIT 模型，请先完成录制和训练")
    return files[-1].parent


def observe(args, root, metadata):
    binding = metadata["binding"]
    if not binding:
        raise ValueError("缺少 NERO_RIGHT_FOLLOWER_CAN")
    interface = resolve_can(binding[7:]) if binding.startswith("serial:") else binding
    decoder = Decoder()
    recorder = monitor = None
    spans = JointRanges()
    active = False
    trigger = None
    end = cue(0)["end"]
    extra = 0
    if args.action == "monitor":
        run = model_directory(args, root)
        print("只读推理，模型", run)
        monitor = Monitor(run, metadata)
    if args.action == "record":
        if not sys.stdin.isatty():
            raise ValueError("请在终端按 R 准备或暂停录制")
        print("先看示范，按 R 准备，右从臂动起来后开始录制。保持空载、无接触。")
        print(f"每轮 {LOOP//100} 秒，同一动作连续示范 {REPEATS} 遍后自动暂停。")
        print("R 取消等待或暂停录制，Q 保存退出。")
    print(f"右从臂 {interface} · MIT · 只收不发 · 100 Hz · q 退出")
    start = report = time.monotonic()
    count = 0
    peak = np.zeros(7)
    seen = 0
    speed = 0.
    with keyboard() as fd, Guide(args.action == "record" and not args.text) as guide:
        try:
            for row in listen(interface, decoder):
                now = time.monotonic()
                if args.seconds and now-start >= args.seconds:
                    break
                key = keypress(fd, guide)
                if key is not None:
                    if key in (b"q", b"\x04", b""):
                        break
                    if key == b"r" and args.action == "record":
                        if active:
                            recorder.pause()
                            spans.pause()
                            active = False
                            print("录制暂停")
                        elif trigger is not None:
                            trigger = None
                            print("已取消等待，按 R 重新准备")
                        else:
                            trigger = MotionStart()
                            end = cue(accepted(recorder) - extra)["end"]
                            print("等待右从臂运动，尚未录制。按 R 取消等待")
                lead_in = trigger.feed(row) if trigger is not None else None
                if lead_in:
                    if recorder is None:
                        path = root/"data"/datetime.now().strftime("%Y%m%d_%H%M%S_%f.h5")
                        recorder = Recording(path, metadata)
                        print("保存到", path)
                    trigger = None
                    active = True
                    print("检测到运动，正在录制")
                residual = None
                if row is not None:
                    stamp, values = row
                    seen += 1
                    count += 1
                    peak = np.maximum(peak, np.abs(values[4]))
                    if active:
                        for ts, sample in lead_in or (row,):
                            recorder.add(ts, sample)
                            spans.add(ts, sample[0])
                    if monitor is not None:
                        residual = monitor.update(stamp, values)
                if args.action == "record":
                    recorded = accepted(recorder)
                    position = recorded - extra
                    if active and position >= end:
                        recorder.pause()
                        spans.pause()
                        active = False
                        # After a signal gap the first 50 valid frames count together.
                        # Keep them in this episode without shortening the next move.
                        extra += position - end
                        position = end
                        print(status_line(position, complete=True))
                    if trigger is not None:
                        state = "armed" if row is not None else "armed_missing"
                    elif active:
                        # Display new samples immediately, including the first 49.
                        # Finishing a move still requires retained data above.
                        position = min(end - 1, recorder.count + len(recorder.pending) - extra)
                        state = "record" if row is not None else "missing"
                    elif position == end:
                        state = "complete"
                    elif recorder is not None:
                        state = "pause"
                    else:
                        state = "ready" if row is not None else "waiting"
                    guide.show(now, position, MODE, state, speed if row is not None else 0., recorded, spans)
                if now-report < (.2 if monitor else 1.):
                    continue
                speed = count/(now-report)
                label = f"有效 {speed:5.1f} Hz"
                rates = decoder.source_rates(now-report)
                if not monitor:
                    label += "  角度/电流/目标最低帧率 %.0f/%.0f/%.0f Hz" % rates
                if args.action == "record":
                    prompt = ("等待起动，R 取消" if trigger is not None else
                              "录制中，R 暂停" if active else "未录制，R 准备")
                    label += f"  {prompt} · 已录 {recorded/100:.1f}s"
                if row is None:
                    print(label, decoder.reason or "缺少连续反馈，暂无估计")
                elif monitor:
                    if residual is None:
                        print(label, f"等待连续数据 {len(monitor.buffer.rows)}/{HISTORY}")
                    else:
                        print(label, "外力矩估计 J1–J7 (N·m)", numbers(residual),
                              f"  L1 {np.abs(residual).sum():.3f}")
                else:
                    print(label, "七轴峰值电流 (A)", numbers(peak),
                          f"  最大跟踪误差 {max(abs(values[2]-values[0])):.4f} rad")
                if args.action == "record":
                    print(status_line(position), "· 保持空载、无接触")
                    if recorder is not None:
                        print("本段实测跨度" if active else "上段实测跨度", "  ".join(
                            f"J{j} {v:.1f}°" for j, v in enumerate(spans.snapshot()[0], 1)))
                report, count = now, 0
                peak.fill(0)
        except KeyboardInterrupt:
            pass
        finally:
            if recorder is not None:
                recorder.close()
                print(f"已保存 {recorder.count} 帧，丢弃过短片段 {recorder.dropped} 帧，{recorder.path}")
    if args.seconds and not seen:
        raise ValueError(decoder.reason or "未收到有效的七轴反馈")


def execute(args):
    meta = profile(MODE, os.environ.get("NERO_RIGHT_FOLLOWER_CAN", ""))
    root = args.root/MODE
    if args.action == "twin":
        try:
            os.environ.setdefault("MUJOCO_GL", "egl")
            from .twin_session import run
            run(args, root, meta, model_directory(args, root))
        except ImportError as exc:
            raise RuntimeError(f"数字孪生依赖不可用，{exc}") from exc
    elif args.action == "preview":
        preview(args)
    elif args.action == "coverage":
        files = args.data or sorted((root/"data").glob("*.h5"))
        report_ranges(files, meta)
    elif args.action == "train":
        files = args.data or sorted((root/"data").glob("*.h5"))
        train_model(files, root/"models", meta, args.epochs, args.device)
    else:
        observe(args, root, meta)


def menu(args):
    options = {
        "1": ("check", "只读检查七轴信号"),
        "2": ("train", "训练并验证 MIT 模型"),
        "3": ("monitor", "只读显示七轴外力矩"),
        "4": ("preview", "离线预览十个动作（不连接 CAN）"),
        "5": ("coverage", "查看已保存数据的七轴角度范围和单段最大跨度"),
        "t": ("twin", "只读数字孪生（真机与 NEXT 仿真对比）"),
    }
    while True:
        print("\nNEXT · 右从臂 · MIT · 不使能、不控制机械臂")
        for key, (_, label) in options.items():
            print(f"  {key}. {label}")
        print("  b. 返回")
        try:
            key = input("NEXT > ").strip().lower()
            if key in ("b", "q"):
                return
            if key in options:
                args.action = options[key][0]
                execute(args)
        except (KeyboardInterrupt, EOFError):
            return
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print("NEXT 未完成，", exc, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["menu","check","record","train","monitor","preview","coverage","twin"], nargs="?", default="menu")
    # Accept existing MIT launch commands without advertising a mode selector.
    parser.add_argument("--mode", choices=[MODE], help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2]/"runs/nero_next")
    parser.add_argument("--data", type=Path, nargs="+", help="训练或统计用 H5，twin 指定单份 H5 即离线回放")
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=-1,
                        help="twin 注入力矩 = 此符号 × NEXT 电机力矩残差")
    parser.add_argument("--run", type=Path, help="指定推理模型目录")
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seconds", type=float, help="限制监听时长")
    parser.add_argument("--text", action="store_true", help="只显示终端信息，twin 离线回放时全速计算")
    args = parser.parse_args()
    if args.action == "menu":
        menu(args)
    else:
        execute(args)


if __name__ == "__main__":
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"NEXT 未完成，{exc}")
