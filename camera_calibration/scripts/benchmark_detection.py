"""Compare full-board early return with the exhaustive detector on identical pixels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from stereo_calibration.config import DEFAULT_PRESET, PRESETS, load_board
from stereo_calibration.detection import detect_charuco_robust, setup_charuco_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="A native mono image or side-by-side stereo image")
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--board", choices=PRESETS, default=DEFAULT_PRESET)
    parser.add_argument("--board-json")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Use at least three measured repetitions.")
    config = load_board(args.board_json) if args.board_json else PRESETS[args.board]
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Cannot read image.")
    if args.stereo and gray.shape[1] % 2:
        parser.error("Stereo width must be even.")
    views = np.hsplit(gray, 2) if args.stereo else [gray]
    board = config.create()
    detector = setup_charuco_detector(board)
    timings, results = {False: [], True: []}, {}
    for index in range(args.repeats + 2):
        # Alternate order to reduce warm-cache / thermal ordering bias.
        for fast in (False, True) if index % 2 else (True, False):
            start = perf_counter()
            current = [
                detect_charuco_robust(view, board, detector, fast_path=fast)[0] for view in views
            ]
            elapsed = (perf_counter() - start) * 1000
            if index >= 2:
                timings[fast].append(elapsed)
            results[fast] = current
    comparisons = []
    for old, new in zip(results[False], results[True]):
        if old is None or new is None:
            comparisons.append({"same_detection": old is None and new is None})
        else:
            same = np.array_equal(old.ids, new.ids)
            comparisons.append(
                {
                    "corners": len(new.ids),
                    "same_ids": same,
                    "maximum_corner_delta_px": float(
                        np.max(np.linalg.norm(old.corners - new.corners, axis=-1))
                    )
                    if same
                    else None,
                }
            )
    report = {
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "image": Path(args.image).name,
        "image_size": [gray.shape[1], gray.shape[0]],
        "board": config.to_dict(),
        "repeats": args.repeats,
        "timing_scope": "Detection for all eyes sequentially, identical native pixels; two warm-ups excluded.",
        "measurements": {
            "fast" if key else "exhaustive": {
                "median_ms": float(np.median(value)),
                "p95_ms": float(np.percentile(value, 95)),
            }
            for key, value in timings.items()
        },
        "median_reduction_percent": 100
        * (1 - np.median(timings[True]) / np.median(timings[False])),
        "accuracy_comparison": comparisons,
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(encoded)
    print(encoded)


if __name__ == "__main__":
    main()
