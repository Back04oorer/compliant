"""Compatibility entry point; implementation lives in stereo_calibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calibration.viewer import main

if __name__ == "__main__":
    raise SystemExit(main(["--mono", *sys.argv[1:]]))
