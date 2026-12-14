"""Passively record right follower gripper feedback as raw SocketCAN samples."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import select
import signal
import socket
import struct
import sys
import termios
import time
import tty

from rclpy.serialization import serialize_message
import rosbag2_py
from std_msgs.msg import Float64, UInt8, UInt8MultiArray

from can_by_serial import resolve_can

PROJECT = Path(__file__).resolve().parents[2]
FRAME = struct.Struct("=IB3x8s")
TOPIC_PREFIX = "/right/follower/gripper/"
TOPICS = {
    "elapsed_s": Float64, "width_mm": Float64, "effort_n": Float64,
    "status": UInt8, "mode": UInt8, "can_0x2a8": UInt8MultiArray,
}


@contextmanager
def open_mcap(folder):
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    try:
        for index, (name, message_type) in enumerate(TOPICS.items(), 1):
            writer.create_topic(rosbag2_py.TopicMetadata(
                id=index, name=TOPIC_PREFIX + name, type="std_msgs/msg/" + message_type.__name__,
                serialization_format="cdr"))
        yield writer
    finally:
        writer.close()


def write_sample(writer, timestamp_ns, elapsed, data):
    position, effort_raw, status, mode = struct.unpack(">ihBB", data)
    width = position / 1000 if mode == 0 else None
    effort = effort_raw / 1000
    values = {"elapsed_s": elapsed, "width_mm": width, "effort_n": effort,
              "status": status, "mode": mode, "can_0x2a8": data}
    for name, value in values.items():
        if value is not None:
            message = TOPICS[name](data=value)
            writer.write(TOPIC_PREFIX + name, serialize_message(message), timestamp_ns)
    return width, effort, mode


@contextmanager
def single_key_input():
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def record(bus, writer):
    last_report = 0
    last_frame = None
    start = time.monotonic()
    print("正在录制右从臂夹爪原始反馈到 MCAP，按 q 保存退出。", flush=True)
    with single_key_input() as keyboard:
        while True:
            ready, _, _ = select.select([bus, keyboard], [], [], 0.25)
            now = time.monotonic()
            if keyboard in ready:
                key = os.read(keyboard, 1).decode("ascii", errors="ignore").lower()
                if key in ("q", "\x04"):
                    return
            if bus in ready:
                can_id, size, data = FRAME.unpack(bus.recv(FRAME.size))
                if can_id != 0x2A8 or size != 8:
                    continue
                width, effort, mode = write_sample(writer, time.time_ns(), now-start, data)
                last_frame = now
                if now-last_report >= 1:
                    display = f"{width:.2f} mm" if width is not None else f"开度不可用 (mode={mode})"
                    print(f"\r开度 {display}  effort {effort:.3f} N   ",
                          end="", flush=True)
                    last_report = now
            if now - (last_frame if last_frame is not None else start) > 2 and now-last_report >= 2:
                print("\n未收到 0x2A8 夹爪反馈，请检查右从臂接线及 CAN 状态。", flush=True)
                last_report = now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT/"runs"/"right_gripper")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("请在交互式终端中运行")
    interface = resolve_can(args.binding[7:]) if args.binding.startswith("serial:") else args.binding
    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", 0x2A8, socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK))
        bus.bind((interface,))
        folder = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        print(f"{args.binding} → {interface}\n{folder}", flush=True)
        bag = folder / "gripper"
        with open_mcap(bag) as writer:
            try:
                record(bus, writer)
            except KeyboardInterrupt:
                pass
        print(f"\nMCAP 已保存到 {bag}", flush=True)


def stop_recording(signum, frame):
    raise KeyboardInterrupt



if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_recording)
    signal.signal(signal.SIGHUP, stop_recording)
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"录制失败：{exc}")
