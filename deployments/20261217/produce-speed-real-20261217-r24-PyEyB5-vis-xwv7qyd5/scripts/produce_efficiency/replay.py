"""Exercise ordinary FP plus a forced failed fit on the same registered frames."""

import json
import sys
from time import perf_counter

import numpy as np

from sim.piper_fast_grasp.produce_camera import PreviewModels
from sim.piper_fast_grasp.produce_camera_gpu import BatchTracker
from sim.piper_fast_grasp.produce_recovery_loop import FreshView

from .planar import MODE, TableView


class Compare(TableView):
    def locate(self, name, rgb, depth, mask, cloud, initial, tracked=None):
        # Keep the same live FP proposal for the counterfactual. Never rerun
        # the network or advance its tracking state twice in one frame.
        fp = self.models.est[name]
        orig = self.models.refine

        def refine(n, pose, c):
            self.proposal = np.linalg.solve(self.models.base, pose)
            return orig(n, pose, c)

        self.models.refine = refine
        self.proposal = None
        try:
            result = super().locate(name, rgb, depth, mask, cloud, initial, tracked)
            if (
                name == "banana"
                and self.proposal is not None
                and fp.pose_last is not None
            ):

                def reject(*args):
                    self.models.rejection = "FIT 0%"

                self.models.refine = reject
                saved = self.poses.copy(), self.rejections.copy(), self.table_pose
                self.poses = {}
                self.table_pose = None
                try:
                    self.alt = super().locate(
                        name, rgb, depth, mask, cloud, initial, self.proposal
                    )[0]
                    self.alt_pose = self.poses.get(name)
                finally:
                    self.poses, self.rejections, self.table_pose = saved
            return result
        finally:
            self.models.refine = orig


def main(paths):
    with np.load(paths[0]) as f:
        m = PreviewModels(f["K"], f["base"])
    batch = BatchTracker(m)
    for path in paths:
        view = Compare(m, batch)
        base, forced = FreshView(), FreshView()
        stats = {"primary": 0, "ready": 0, "table": 0, "table_ready": 0}
        diff = []
        times = []
        with np.load(path) as f:
            np.testing.assert_allclose(f["K"], m.K)
            np.testing.assert_allclose(f["base"], m.base)
            for rgb, z, t in zip(f["rgb"], f["z"], f["t"], strict=True):
                start = perf_counter()
                view.alt_pose = None
                view.track(rgb, z.astype(np.float32) * float(f["scale"]), t)
                elapsed = perf_counter() - start
                times.append(elapsed * 1e3)
                base.update(view, t, t + elapsed)
                stats["ready"] += int(base.latest is not None)
                primary = view.poses.get("banana")
                stats["primary"] += int("FP 3D" in view.labels.get("banana", ""))
                if (
                    view.alt_pose is None
                    or view.alt != MODE
                    or "EDGE" in view.labels["banana"]
                ):
                    forced.reset()
                    continue
                pose = view.alt_pose
                if primary is not None:
                    ang = np.arccos(
                        np.clip(
                            primary[:2, 0]
                            @ pose[:2, 0]
                            / np.linalg.norm(primary[:2, 0]),
                            -1,
                            1,
                        )
                    )
                    diff.append(
                        [
                            1000 * np.linalg.norm(primary[:2, 3] - pose[:2, 3]),
                            np.degrees(ang),
                        ]
                    )
                stats["table"] += 1
                view.labels["banana"] = "banana-1  " + MODE
                view.poses["banana"] = view.table_pose = pose
                forced.update(view, t, t + elapsed)
                stats["table_ready"] += int(forced.latest is not None)
        assert stats["primary"] and stats["table_ready"]
        assert np.percentile(diff, 95, axis=0)[0] < 7.0
        view.track(np.zeros_like(rgb), np.zeros_like(z, dtype=np.float32), t + 0.04)
        forced.update(view, t + 0.04, t + 0.05)
        assert not view.poses and forced.latest is None and view.table_pose is None
        print(
            "RESULT",
            json.dumps(
                dict(
                    path=path,
                    n=len(times),
                    **stats,
                    xy_mm_yaw_deg=np.round(
                        np.percentile(diff, [50, 95, 100], axis=0), 3
                    ).tolist(),
                    p95_ms=float(np.percentile(times[1:], 95)),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
