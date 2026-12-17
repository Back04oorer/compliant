"""Geometric coverage from archived D435 clouds. No claim about live tracking accuracy."""

import json
from pathlib import Path

import numpy as np

from sim.piper_fast_grasp.produce_camera import calibration
from sim.piper_fast_grasp.produce_layout import CENTER, HALF
from sim.piper_fast_grasp.produce_tabletop import table_plane
from sim.piper_fast_grasp.produce_vision import NAMES, detections

from .survey import OUT


def archives():
    _, K, T, _ = calibration()
    inv = np.linalg.inv(T)
    records = []
    for f in sorted(Path("outputs/produce_fp").glob("legion*rgbd.npz")):
        with np.load(f) as d:
            np.testing.assert_allclose(d["K"], K)
            np.testing.assert_allclose(d["T"], T)
            for im, z in zip(d["rgb"], d["depth"] * d["scale"]):
                plane = table_plane(z, K, T)
                if plane is None:
                    continue
                view = detections(im, z, K, T, preview=True)
                shapes = {}
                for name, (_, points) in view.items():
                    points = points.copy()
                    local = points[:, :2] - CENTER
                    points[:, 2] -= local @ plane[:2] + plane[2]
                    v = np.linalg.eigh(np.cov(local.T))[1][:, -1]
                    basis = np.column_stack((v, [-v[1], v[0]]))
                    xy = local @ basis
                    # Estimate the silhouette midpoint, not a reconstructed FP pose.
                    points[:, :2] = xy - np.percentile(xy, [1, 99], axis=0).mean(axis=0)
                    shapes[name] = points[::5]
                records.append((shapes, plane, z))
    return records, K, inv


def footprint(xy, yaw, shape, plane, K, inv):
    c, s = np.cos(yaw), np.sin(yaw)
    ps = shape.copy()
    ps[:, :2] = xy + shape[:, :2] @ np.array([[c, s], [-s, c]])
    ps[:, 2] += (ps[:, :2] - CENTER) @ plane[:2] + plane[2]
    edge = np.mean((np.abs(ps[:, :2] - CENTER) > HALF).any(1))
    pix = (ps @ inv[:3, :3].T + inv[:3, 3]) @ K.T
    uv = pix[:, :2] / pix[:, 2:]
    inside = ((uv >= 0) & (uv < [640, 480])).all(1)
    return (edge <= 0.05, inside.mean() >= 0.95)


def main():
    bank, K, inv = archives()
    print(len(bank), [sum(n in v for v, _, _ in bank) for n in NAMES])
    result = {}
    for label in ["normal", "x-42", "x-41", "x-40", "x-39", "x-37", "x-34", "x-32"]:
        values = {}
        rows = json.loads((OUT / ("final_" + label + ".json")).read_text())
        for n in NAMES:
            samples = [(v[n], plane) for v, plane, _ in bank if n in v]
            matched = [r for r in rows if r["name"] == n]
            gates = []
            for i, row in enumerate(matched):
                x, y, a = row["observed"]
                edge, view = footprint([x, y], a, *samples[i % len(samples)], K, inv)
                center = (np.abs(np.array([x, y]) - CENTER) <= HALF).all()
                gates.append(
                    [center, edge, view, center and edge and view and row["good"]]
                )
            vals = np.array(gates)
            values[n] = dict(
                zip(
                    ("n", "center", "edge_pass", "in_frame", "both_and_flight"),
                    [len(vals), *map(int, vals.sum(0))],
                )
            )
        result[label] = values
        print(
            label,
            [
                (n, v["edge_pass"], v["in_frame"], v["both_and_flight"])
                for n, v in values.items()
            ],
        )
    (OUT / "final_visibility.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
