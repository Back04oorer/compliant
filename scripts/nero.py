#!/usr/bin/env python3
"""Preview or launch the AgileX NERO with its parallel gripper in ROS 2."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = {
    "preview": ("agx_arm_description", "display.launch.py"),
    "plan": ("agx_arm_moveit", "demo.launch.py"),
    "robot": ("agx_arm_ctrl", "start_single_agx_arm_moveit.launch.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=LAUNCH)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--config", type=Path, default=ROOT / "config/hardware.local.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cmd = ["ros2", "launch", *LAUNCH[args.action], "arm_type:=nero", "effector_type:=agx_gripper"]
    if args.action == "robot":
        if args.execute and not args.config.is_file():
            parser.error("Select a reviewed NERO hardware configuration with --config")
        path = args.config if args.config.is_file() else ROOT / "config/hardware.example.json"
        cfg = json.loads(path.read_text())
        port = cfg.get(f"robot_{args.side}_can", "")
        if cfg.get("arm_type") != "nero" or not re.fullmatch(r"[a-zA-Z][\w-]{0,14}", port):
            parser.error("Configure the NERO model and a SocketCAN interface for the selected arm")
        if args.execute and cfg.get("hardware_reviewed") is not True:
            parser.error("Verify the NERO CAN mapping and set hardware_reviewed=true")
        cmd += [f"namespace:={args.side}", f"can_port:={port}", "auto_enable:=false"]
    print(shlex.join(cmd), flush=True)
    if not args.execute:
        print("PREVIEW ONLY. Add --execute to launch.")
        return 0
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        parser.exit(2, "Source the AgileX ROS 2 workspace first. See docs/01_startup.md\n")


if __name__ == "__main__":
    raise SystemExit(main())
