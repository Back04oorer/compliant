"""Visible depth spans in earlier tabletop samples. These are not caliper measurements."""

from pathlib import Path

import numpy as np

from sim.piper_fast_grasp.produce_tabletop import CENTER, table_plane
from sim.piper_fast_grasp.produce_vision import detections


def spans(path):
    with np.load(path) as d:
        K, T = d["K"], d["T"]
        for rgb, raw in zip(d["rgb"], d["depth"], strict=True):
            z = raw * float(d["scale"])
            plane = table_plane(z, K, T)
            obs = detections(rgb, z, K, T, preview=True).get("banana")
            if obs is None or plane is None:
                continue
            _, points = obs
            h = points[:, 2] - (points[:, :2] - CENTER) @ plane[:2] - plane[2]
            centered = points[:, :2] - points[:, :2].mean(0)
            x, y = (centered @ np.linalg.eigh(centered.T @ centered)[1][:, ::-1]).T
            section = y[abs(x) < 0.006]
            if len(section) < 10:
                continue
            yield 1000 * np.array(
                [
                    np.ptp(x),
                    np.ptp(np.percentile(section, [1, 99])),
                    np.percentile(h, 95),
                ]
            )


if __name__ == "__main__":
    for f in ["legion_3d_rgbd.npz", "legion_rgbd.npz"]:
        rows = np.array(list(spans(Path("outputs/produce_fp") / f)))
        print(
            f,
            len(rows),
            "length/width/height (mm)",
            np.round(np.median(rows, axis=0), 2),
        )
