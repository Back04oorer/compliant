"""Compatibility entry point; implementation lives in stereo_calibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calibration.cli import main
from stereo_calibration.marker_preview import (  # noqa: F401
    create_charuco_board,
    detect_markers_robust,
    setup_detector,
)

if __name__ == "__main__":
    sys.argv.insert(1, "intrinsics")
    main()
