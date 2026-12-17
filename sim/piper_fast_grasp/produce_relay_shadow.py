"""Legion read-only trial. The only actuators in this module are simulated."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .produce_continuous import fast, toss
from .produce_once import Lock
from .produce_relay import CENTER, HALF, Toss, acquire
from .produce_speed import OUT, SpeedRelay
from .produce_vision import Track, Tracker

WEIGHTS = OUT / "edges" / "selected.npz"


class Shadow(SpeedRelay):
    """Recreate the measured placement, never overwrite simulated arm feedback."""

    def __init__(self):
        super().__init__(850011, WEIGHTS)
        self.observe = lambda: None
        self.consumed = {}
        self.fault = None

    def supply(self, lock):
        name, uid = lock.name, lock.track.uid
        if self.fault or self.waiting or self.consumed.get(name) == uid:
            return False
        if (
            (self.active and not self.active.released)
            or name in self.placements
            or self._blocked()
        ):
            return False
        pose = lock.track.pose.copy()
        pose[2, 3] += lock.dz
        xyz, yaw = lock.track.xyza()
        if not np.isfinite(pose).all() or np.any(abs(xyz[:2] - CENTER) > HALF):
            return False
        if abs((yaw + np.pi / 2) % np.pi - np.pi / 2) > 0.4:
            return False
        p = np.array([*xyz[:2], yaw])
        self.placements[name] = p
        toss.Table.place(self, name)
        self.supplied += 1
        self.waiting = Toss(name, self.supplied, self.clock, p.tolist())
        # The upstream tracker has already checked the age and stable-frame count.
        self.vision.tracks[name] = Track(
            uid, pose, self.clock * 0.01, hits=lock.track.hits
        )
        self.consumed[name] = uid
        return True

    def advance_shadow(self):
        if self.fault:
            return
        try:
            self.step()
        except (RuntimeError, fast.SpeedLimit) as e:
            self.fault = "speed" if isinstance(e, fast.SpeedLimit) else str(e)
            print("SIM STOP", self.fault, self.peak, flush=True)


def from_log(path):
    """Use a real lock and the initial measured state, never replay motor commands."""
    data = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in data if r["event"] == "target_accepted"]
    start = rows[0]
    table = Shadow()
    table.d.qpos[table.pos] = table.d.ctrl[:7] = start["q_in"]
    table.d.qvel[table.vel] = start["qd_in"]
    table.width = table.delayed = start["width_in"]
    table.d.ctrl[7:] = table.d.qpos[table.fingers] = [
        0.5 * table.width,
        -0.5 * table.width,
    ]
    table.hold = table.d.ctrl[:7].copy()
    name = start["fruit"]
    lock = Lock(
        name,
        Track(name + "-recorded", np.array(start["pose"]), 0.0, hits=2),
        start["mesh_dz"],
    )
    if not table.supply(lock):
        raise ValueError("Recorded pose outside the supported region")
    for _ in range(450):
        table.advance_shadow()
        if table.fault or table.results:
            break
    velocities = np.abs([r["qd_in"] for r in rows])
    report = {
        "weights": str(WEIGHTS),
        "source": name,
        "samples": len(rows),
        "recorded_peak_rad_s": velocities.max(0).tolist(),
        "simulated_peak_rad_s": table.peak,
        "simulated_joint_peaks_rad_s": table.peaks.tolist(),
        "attenuated_ticks": table.attenuated,
        "failure": table.fault,
        "simulated": asdict(table.results[0]) if table.results else None,
    }
    print(json.dumps(report, allow_nan=False), flush=True)
    if table.fault or not table.results:
        raise RuntimeError("Shadow rollout failed")
    return report


def live():
    import cv2
    import mujoco

    from .produce_camera import CameraView, PreviewModels, calibration
    from .produce_camera_gpu import BatchTracker
    from .produce_once_live import frames

    serial, K, base, maps = calibration()
    models = PreviewModels(K, base)
    view = CameraView(models, BatchTracker(models))
    xy = CENTER + HALF * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = np.column_stack((xy, np.full(4, 0.002), np.ones(4)))
    projection = K @ np.linalg.solve(base, corners.T)[:3]
    view.zone = np.rint((projection[:2] / projection[2]).T).astype(np.int32)
    monitor = Tracker(None)
    t = Shadow()
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.36, -0.21, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.45, 3, -14
    window = "Legion | D435 + Speed PPO | SIM ONLY - NO ARM OUTPUT"
    print("SIM ONLY SpeedRelay", WEIGHTS, flush=True)
    with frames(serial, maps) as stream, mujoco.Renderer(t.m, 480, 640) as renderer:
        deadline = time.monotonic()
        log_time = 0.0
        for rgb, depth, stamp in stream:
            marks, _ = view.track(rgb, depth, stamp)
            now = time.monotonic()
            monitor.accept(
                stamp,
                {
                    n: (uid, view.poses.get(n))
                    for n, (uid, _) in monitor.request().items()
                },
                now - stamp,
            )
            while deadline < now:
                t.advance_shadow()
                deadline += 0.01
            choice = acquire(monitor, now) if len(view.labels) == 1 else None
            if choice:
                name, uid, _ = choice
                lock = Lock.camera(name, monitor.tracks[name], models.support[name])
                if t.supply(lock):
                    print("SIM ONLY", uid, flush=True)
            while t.results:
                print("SIM RESULT", asdict(t.results.popleft()), flush=True)
            if now - log_time > 4.0:
                print(
                    "D435",
                    view.labels,
                    "age_ms",
                    round((now - stamp) * 1000),
                    "SIM",
                    t.phase,
                    t.fault,
                    "peak_rad_s",
                    round(t.peak, 3),
                    "attenuated_ticks",
                    t.attenuated,
                    flush=True,
                )
                log_time = now
            frame = view.draw(rgb, marks, "D435 | 20 x 30 cm | one prop | Q exit")
            renderer.update_scene(t.d, camera=cam)
            sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            msg = "STOP " + t.fault if t.fault else t.phase.upper()
            cv2.rectangle(sim, (0, 440), (640, 480), (17, 29, 39), -1)
            cv2.putText(
                sim,
                f"SIM ONLY   {msg}   peak {t.peak:.2f} rad/s",
                (13, 467),
                0,
                0.63,
                (163, 250, 222),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window, np.hstack([frame, sim]))
            if (
                cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--log", type=Path)
    mode.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    if args.log:
        from_log(args.log)
    else:
        live()
