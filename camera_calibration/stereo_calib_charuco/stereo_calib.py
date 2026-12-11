"""Compatibility entry point; implementation lives in stereo_calibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calibration.artifacts import load_intrinsics  # noqa: F401
from stereo_calibration.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "stereo")
    main()
