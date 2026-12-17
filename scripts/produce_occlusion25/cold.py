"""Measure hints from fragments with no tracking history on existing RGB-D clips."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.produce_occlusion25.replay import sequence
from sim.piper_fast_grasp.produce_vision import detections


def check(paths):
    totals = Counter()
    for path in paths:
        with np.load(path) as data:
            k = data["K"]
            base = data["T" if "T" in data else "base"]
        for mode in ("clean", "stress"):
            for _, rgb, z, _, name, _, fraction in sequence(path, mode, k, base):
                fragments = []
                det = detections(rgb, z, k, base, preview=True, fragments=fragments)
                if 0 < fraction < 1:
                    totals["partial"] += 1
                    totals["hint"] += int(
                        any(orange == (name == "carrot") for _, orange in fragments)
                    )
                    totals["retained target component"] += int(name in det)
                elif fraction == 0:
                    totals["clear"] += 1
                    totals["false hint"] += int(bool(fragments))
    print(dict(totals))


if __name__ == "__main__":
    check(map(Path, sys.argv[1:]))
