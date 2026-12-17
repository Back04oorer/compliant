"""Check the complete bimanual mapping, then prepare the requested role's links."""
import argparse
import os
from pathlib import Path
import sys

from pure_teleop.internal.can_setup import configured_bitrate, ensure_can_up, read_can_link


def right_leader_running(proc=Path("/proc")):
    # A leader started before the two startup modes existed holds no right.lock.
    for process in proc.glob("[0-9]*"):
        try:
            if (process / "comm").read_text().strip() != "nero_ctrl_node":
                continue
            if b"__ns:=/master_right" in (process / "cmdline").read_bytes().split(b"\0"):
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def prepare(mode, require_up=False):
    bitrate = configured_bitrate()
    used = set()
    selected = {}
    sides = ("right",) if os.environ.get("NERO_TELEOP_SCOPE") == "right" else ("left", "right")
    for side in sides:
        for role in ("leader", "follower"):
            label = f"{side} {role}"
            key = f"NERO_{side.upper()}_{role.upper()}_CAN"
            name = os.environ.get(key)
            if not name:
                raise ValueError(f"请在 config/local.env 填写 {key}")
            link = read_can_link(name, bitrate)
            if link.name in used:
                raise ValueError(f"{label} 的接口 {link.name} 已被其他角色使用")
            used.add(link.name)
            print(f"{label:16} {link.name:16} {'UP' if link.up else 'DOWN'}", flush=True)
            if role == mode or mode in ("pair", "activate"):
                if require_up:
                    if not link.up:
                        raise RuntimeError(f"{label} ({link.name}) 为 DOWN，请先在 tui 主菜单选 1 激活 CAN 口。")
                else:
                    selected[label] = link.name
    if selected:
        ensure_can_up(selected, bitrate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "leader", "follower", "pair", "activate"))
    parser.add_argument("--require-up", action="store_true")
    args = parser.parse_args()
    try:
        if args.mode == "leader" and right_leader_running():
            raise RuntimeError("右主臂已在运行，请先退出原主臂再切换模式。")
        prepare(args.mode, args.require_up)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
