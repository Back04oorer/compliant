"""Replay a stalled FP invocation on cached D435 frames, with no device access."""

import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.produce_efficiency.planar import TableView
from sim.piper_fast_grasp.produce_camera import PreviewModels
from sim.piper_fast_grasp.produce_camera_gpu import BatchTracker
from sim.piper_fast_grasp.produce_recovery_real import Reacquire

from .vision import Tracking


def run(path):
    with np.load(path) as f:
        m = PreviewModels(f["K"], f["base"])
        frames = list(
            zip(f["rgb"], f["z"].astype(np.float32) * float(f["scale"]), strict=True)
        )
    view = TableView(m, BatchTracker(m))
    loop = SimpleNamespace(vision=Reacquire())
    owner = object()
    with ThreadPoolExecutor(max_workers=1) as ex:
        v = Tracking(view, ex)
        ex.submit(view.track, *frames[0], monotonic()).result()
        track = view.track
        stamps = []

        def delayed(rgb, depth, t):
            stamps.append(t)
            if len(stamps) == 1:
                sleep(0.24)
            return track(rgb, depth, t)

        loop.vision.reset()
        request = loop.vision.request
        samples = []
        begin = monotonic()
        with patch.object(view, "track", delayed):
            for i, pair in enumerate(frames):
                sleep(max(0.0, begin + i / 30 - monotonic()))
                now = monotonic()
                samples.append(now)
                v.poll(loop, owner, *pair, now, None)
                lock = request.get("banana")
                if lock is not None:
                    assert lock.track.stamp in stamps[1:]
                    assert lock.track.hits >= 3 and lock.track.stamp > request.after
                    print(
                        "LOCK",
                        i + 1,
                        "frames",
                        len(stamps),
                        "processed",
                        v.delayed,
                        "expired",
                        lock.track.hits,
                        "hits",
                        flush=True,
                    )
                    break
            else:
                raise RuntimeError("no fresh re-lock")
        assert v.delayed >= 1 and len(stamps) >= 4
        assert max(np.diff(samples)) < 0.20
        print("largest capture gap ms", round(max(np.diff(samples)) * 1000, 1))
        print("result age ms", round((samples[-1] - lock.track.stamp) * 1000, 1))


if __name__ == "__main__":
    run(sys.argv[1])
