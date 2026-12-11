"""The launcher finds only this project's dashboard servers on the requested port."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch_gui

VENV = "/home/user/camera_calibration/.venv/bin"


def test_stop_finds_dashboard_servers_but_not_wrappers_or_other_programs(tmp_path):
    def process(pid, *argv):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")

    process(10, f"{VENV}/python", f"{VENV}/stereo-calibrate", "gui", "--no-browser", "--port", "8765")
    process(11, f"{VENV}/python", f"{VENV}/stereo-calibrate", "gui")  # Default port.
    process(12, "/usr/bin/uv", "run", "stereo-calibrate", "gui")  # The wrapper forwards Ctrl+C.
    process(13, f"{VENV}/python", f"{VENV}/stereo-calibrate", "gui", "--port", "8766")
    process(14, f"{VENV}/python", f"{VENV}/stereo-calibrate", "calibrate", "sessions/a")
    process(15, "python3", "-c", "...", "gui", "--port", "8765")  # Not launched as stereo-calibrate.
    process(16, "python3", "server.py", "--port", "8765")
    (tmp_path / "self").mkdir()
    (tmp_path / "17").mkdir()  # Exited while scanning.
    assert sorted(launch_gui.dashboards(8765, tmp_path)) == [10, 11]
    assert launch_gui.dashboards(8766, tmp_path) == [13]
    assert launch_gui.dashboards(9000, tmp_path) == []
