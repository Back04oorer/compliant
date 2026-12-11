#!/usr/bin/env python3
"""Run the Camera Calibration dashboard in this terminal. Press Ctrl+C to close it.

Ctrl+C shuts the app down cleanly: open sessions are saved and the camera is
released. Run from anywhere: ./launch_gui.py  (or: python3 launch_gui.py)
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def is_running(url):
    try:
        with urllib.request.urlopen(f"{url}/api/state", timeout=1) as response:
            state = json.load(response)
        return isinstance(state, dict) and "workspace_id" in state
    except (OSError, ValueError, urllib.error.URLError):
        return False


def dashboards(port, proc_root=Path("/proc")):
    """PIDs of this account's dashboard servers on ``port`` (not ``uv run`` wrappers)."""
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if Path(argv[0]).name == "uv" or "gui" not in argv:
            continue
        if not any(Path(arg).name == "stereo-calibrate" for arg in argv[1:argv.index("gui")]):
            continue
        given = argv[argv.index("--port") + 1] if "--port" in argv[:-1] else "8765"
        if given == str(port):
            found.append(int(entry.name))
    return found


def stop(pids, timeout=15):
    """Shut servers down like Ctrl+C (SIGINT) and wait until they have exited."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    while any(Path(f"/proc/{pid}").exists() for pid in pids):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"The running dashboard (PID {pids[0]}) did not stop in {timeout} s.")
        time.sleep(0.25)


def command(port, no_browser):
    executable = ROOT / ".venv/bin/stereo-calibrate"
    if executable.is_file():
        argv = [str(executable)]
    else:
        uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        if not Path(uv).is_file():
            raise RuntimeError("Install uv, then run: uv sync --locked  (in the project folder)")
        argv = [uv, "run", "--locked", "stereo-calibrate"]
    return argv + ["gui", "--port", str(port)] + (["--no-browser"] if no_browser else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Port must be between 1 and 65535.")
    url = f"http://127.0.0.1:{args.port}"

    if is_running(url) or dashboards(args.port):
        pids = dashboards(args.port)
        if not pids:
            raise RuntimeError(f"Another program is already serving {url}. Use --port with another number.")
        answer = ""
        if sys.stdin.isatty():
            answer = input(f"Camera Calibration is already running at {url} (PID "
                           f"{', '.join(map(str, pids))}). Stop it and start it here? [y/N] ")
        if not answer.strip().lower().startswith("y"):
            print(f"Left it running at {url}", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            return 0
        stop(pids)
        print("Stopped the previous dashboard.", flush=True)

    server = subprocess.Popen(command(args.port, args.no_browser), cwd=ROOT)
    while True:
        try:
            return server.wait()
        except KeyboardInterrupt:
            # The terminal sent Ctrl+C to the server too; let it save and release the camera.
            print("\nClosing Camera Calibration…", flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr, flush=True)
        sys.exit(1)
