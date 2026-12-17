"""Offline only. A falling prop enters the empty zone while r10 holds its last pose.

The only pose supplied to r10 is computed from rendered RGB-D. The simulator clock
also drives the delayed camera and the existing execution/feedback age checks.
"""

import argparse
import json
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from sim.piper_fast_grasp import produce_recovery_real as recovery
from sim.piper_fast_grasp import produce_speed_real as measured
from sim.piper_fast_grasp.foundation_pose import camera_intrinsics
from sim.piper_fast_grasp.produce_camera import CameraView, PreviewModels, calibration
from sim.piper_fast_grasp.produce_probe_session import ProbeSession
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF, NAMES
from sim.piper_fast_grasp.produce_refeed_check import RefeedBench

OUT = Path("outputs/produce_refill")
DT = 0.01


@dataclass(frozen=True)
class Drop:
    name: str
    qpos: np.ndarray
    qvel: np.ndarray
    aim: np.ndarray
    wait: int


def sample(seed, mode, name):
    rng = np.random.default_rng(seed)
    # Paired trials use the same translation, toss speed, tilt and spin.
    radius = [0.056, 0.095] if mode in ("center", "soft", "loose") else HALF
    aim = CENTER + rng.uniform(-1.0, 1.0, 2) * radius
    direction = rng.uniform(0, 2 * np.pi)
    v = rng.uniform(0.25, 0.64) * np.array([np.cos(direction), np.sin(direction)])
    z = rng.uniform(0.115, 0.195)
    vz = rng.uniform(-0.55, -0.1)
    if mode == "soft":
        v *= 0.30
        vz *= 0.4
        z *= 0.45
    flight = (vz + np.sqrt(vz**2 + 2 * 9.81 * (z - 0.024))) / 9.81
    xy = aim - v * flight
    yaw = rng.uniform(-1.0, 1.0) * (
        np.pi / 2 if mode in ("free", "loose") else 0.15
    ) + np.pi * rng.integers(2)
    quat = Rotation.from_euler("xyz", [*rng.uniform(-0.12, 0.12, 2), yaw]).as_quat()
    omega = rng.uniform(-1, 1, 3) * [0.55, 0.55, 1.1]
    if mode == "soft":
        omega *= 0.35
    return Drop(
        name,
        np.r_[xy, z, quat[[3, 0, 1, 2]]],
        np.r_[v, vz, omega],
        aim,
        int(rng.integers(42, 94)),
    )


def put(table, drop):
    j = table.d.joint(drop.name + "_free")
    j.qpos[:] = drop.qpos
    j.qvel[:] = drop.qvel
    mj.mj_forward(table.m, table.d)


def remove(table, name):
    j = table.d.joint(name + "_free")
    j.qpos[:3] = [3.0, 2.0, -2.0]
    j.qvel[:] = 0
    mj.mj_forward(table.m, table.d)


class RGBD:
    def __init__(self, models, tracker, renderer, table, profile):
        self.view = CameraView(models, tracker)
        self.renderer = renderer
        self.t = table
        self.profile = profile
        self.cost = []
        self.clear()
        c = table.m.camera("grasp_top").id
        np.testing.assert_allclose(
            camera_intrinsics(table.m, c, 640, 480), models.K, atol=0.001
        )
        np.testing.assert_allclose(table.d.cam_xpos[c], models.base[:3, 3])
        np.testing.assert_allclose(
            table.d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]),
            models.base[:3, :3],
            atol=1e-6,
        )

    def clear(self):
        self.pending = deque()
        self.frame = 0
        self.age = 0

    def reset_noise(self, seed):
        self.rng = np.random.default_rng(seed + 773)
        self.noise = np.random.default_rng(seed + 1882)
        self.shift = self.rng.uniform(-1.0, 1.0, 2)
        self.offset = self.rng.uniform(-0.001, 0.001)
        self.skipped = 0

    def capture(self):
        r = self.renderer
        r.update_scene(self.t.d, camera="grasp_top")
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        if self.profile != "clean":
            factor = 2.5 if self.profile == "stress" else 1.0
            dx, dy = factor * (self.shift + self.rng.normal(0, 0.25, 2))
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            rgb = cv2.warpAffine(rgb, mat, (640, 480))
            depth = cv2.warpAffine(depth, mat, (640, 480), flags=cv2.INTER_NEAREST)
            depth += factor * (
                self.offset
                + self.noise.standard_normal(depth.shape, dtype=np.float32) * 0.0012
            )
            depth = np.round(depth, 3)
            depth[self.noise.random(depth.shape, dtype=np.float32) < 0.035 * factor] = (
                0.0
            )
        return rgb, depth

    def poll(self):
        # 15 Hz in simulated time, with a FIFO of actual FP estimates, not ground truth.
        now = self.t.d.time
        if self.age == round(self.frame * 100 / 15):
            self.frame += 1
            drop = {"clean": 0.0, "noisy": 0.08, "stress": 0.22}[self.profile]
            if self.rng.random() >= drop:
                rgb, depth = self.capture()
                start = perf_counter()
                self.view.track(rgb, depth, now)
                self.cost.append(perf_counter() - start)
                snap = SimpleNamespace(
                    labels=self.view.labels.copy(),
                    poses={n: x.copy() for n, x in self.view.poses.items()},
                    count=self.view.count.copy(),
                    models=self.view.models,
                )
                lag = {"clean": (5, 6), "noisy": (8, 14), "stress": (12, 23)}[
                    self.profile
                ]
                self.pending.append((now + self.rng.integers(*lag) * DT, now, snap))
            else:
                self.skipped += 1
        self.age += 1
        if self.pending and self.pending[0][0] <= now + 1.0e-7:
            _, stamp, view = self.pending.popleft()
            return stamp, view
        return None


def yaw_deg(pose):
    return float(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])))


def folded(angle):
    return abs((angle + 90) % 180 - 90)


class Series:
    def __init__(self, stack, models, tracker, profile, record):
        self.loop = ProbeSession()
        self.sim = RefeedBench(self.loop.actor.limits)
        self.sim.setup({})
        self.t = self.sim.table
        self.sim.hold = (self.t.home, 0.076)
        self.t.m.vis.quality.offsamples = 2
        r = stack.enter_context(mj.Renderer(self.t.m, height=480, width=640))
        self.camera = RGBD(models, tracker, r, self.t, profile)
        self.log = [] if record else None
        self.uid = ""
        self.request = None
        self.clock = lambda: self.t.d.time
        # Isolated in this process. The installed Legion package uses the same range.
        for module, key, value in [
            (recovery, "monotonic", self.clock),
            (measured, "monotonic", self.clock),
            (measured, "CENTER", CENTER),
            (measured, "HALF", HALF),
        ]:
            stack.enter_context(patch.object(module, key, value))

    def snap(self, phase):
        if self.log is not None:
            self.log.append(
                (
                    self.clock(),
                    self.t.d.qpos.copy(),
                    phase,
                    self.uid,
                    self.hint,
                    self.index,
                )
            )

    def read(self):
        state = self.sim.read()
        state.stamp = state.joint_stamp = self.clock()
        # Approximate the r9 load scale and saturation; contact truth is never observed.
        state.effort = float(np.clip(0.31 * state.effort, -1.5, 1.5))
        return state

    def wait_tick(self):
        self.t.tick(*self.sim.hold)
        result = self.camera.poll()
        lock = None
        if result is not None:
            stamp, view = result
            lock = self.loop.observe(view, stamp, self.clock(), self.read())
            self.hint = self.loop.blocker
            self.uid = " / ".join(view.labels.values())
            self.observations.append(
                (round(self.clock() - self.start, 3), self.uid, self.hint)
            )
        return lock

    def rpc(self, op, **kw):
        reply = self.sim(op, **kw)
        if op == "target":
            phase = kw["phase"]
            if phase == "observe":
                req = self.loop.vision.request
                if self.request is not req:
                    self.request = req
                    self.camera.clear()
                result = self.camera.poll()
                if result is not None:
                    stamp, view = result
                    req.update(view, stamp, self.clock())
            self.snap(phase)
        return reply

    def trial(self, index, seed, mode, name):
        drop = sample(seed, mode, name)
        self.index = index
        self.uid = self.hint = ""
        self.camera.clear()
        self.camera.reset_noise(seed)
        self.observations = []
        self.start = self.clock()
        for _ in range(drop.wait):
            if self.wait_tick() is not None:
                raise RuntimeError("false lock on empty feed zone")
            self.snap("wait")
        row = {
            "n": index,
            "seed": seed,
            "mode": mode,
            "fruit": name,
            "wait_s": drop.wait * DT,
            "aim": drop.aim.tolist(),
            "initial": drop.qpos.tolist(),
            "velocity": drop.qvel.tolist(),
            "hold_after_throw": self.loop.actor.resume is not None,
        }
        put(self.t, drop)
        self.start = self.clock()
        hit = None
        self.observations = []
        body = self.t.d.body(name)
        for _ in range(200):
            lock = self.wait_tick()
            if hit is None and "grasp_table" in self.t.contacts(name)[0]:
                hit = self.clock()
            self.snap("sense")
            if lock is not None:
                break
        row["table_s"] = None if hit is None else round(hit - self.start, 3)
        row["observations"] = self.observations
        row["skipped"] = self.camera.skipped
        row["xy"] = body.xpos[:2].tolist()
        row["yaw"] = yaw_deg(body.xmat.reshape(3, 3))
        row["seen"] = any(
            name + "-" in label
            and "FP 3D" in label.split(name + "-", 1)[1].split(" / ")[0]
            for _, label, _ in self.observations
        )
        row["inside"] = bool(np.all(abs(body.xpos[:2] - CENTER) <= HALF))
        if lock is None:
            hints = [reason for _, _, reason in self.observations[-10:]]
            row.update(
                status="timeout",
                reason=Counter(hints).most_common(1)[0][0] if hints else "no frame",
            )
            return row
        # Only this offline harness supplies the restart event on a new visual lock.
        if not self.loop.start(lock, self.clock(), go=True):
            raise RuntimeError("stale lock")
        self.uid = lock.track.uid
        self.hint = ""
        err = np.linalg.norm(lock.track.pose[:2, 3] - body.xpos[:2])
        row.update(
            uid=self.uid,
            xy_error_mm=round(1e3 * err, 2),
            yaw_error=round(folded(yaw_deg(lock.track.pose) - row["yaw"]), 2),
            lock_s=round(self.clock() - self.start, 3),
            after_landing_s=round(self.clock() - hit, 3) if hit else None,
            observed_yaw=yaw_deg(lock.track.pose),
            frame_age=round(self.clock() - lock.track.stamp, 3),
            speed=float(np.linalg.norm(self.t.d.joint(name + "_free").qvel[:3])),
        )
        a = self.loop.actor
        b = self.sim
        b.name = name
        b.z = body.xipos[2]
        b.held_lift = b.ratio = 0.0
        b.origin = b.impact = None
        b.monitor = True
        self.camera.clear()
        before = len(b.targets)
        try:
            a.execute(lock, self.read, self.rpc, self.clock, Event(), pace=False)
        except (RuntimeError, ValueError) as exc:
            row.update(status="stopped", reason=str(exc), peak=b.ratio, success=False)
            return row
        finally:
            if len(b.targets) > before:
                row["first_phase"] = b.targets[before]["phase"]
        self.loop.completed(a.held_at)
        for _ in range(45):
            self.t.tick(*b.hold)
            self.snap("follow")
        b.monitor = False
        row.update(
            status=a.status,
            peak=b.ratio,
            lift=float(b.held_lift),
            retries=len(a.fresh),
            distance=round(float(b.origin[1] - b.impact[1]), 3)
            if b.impact is not None
            else None,
        )
        row["success"] = bool(
            a.status == "swing"
            and b.held_lift >= 0.07
            and (row["distance"] or 0) > 0.20
        )
        return row


def run(args):
    import torch

    from sim.piper_fast_grasp.produce_camera_gpu import BatchTracker

    torch.manual_seed(17)
    cv2.setNumThreads(1)
    _, K, T, _ = calibration()
    models = PreviewModels(K, T)
    tracker = BatchTracker(models)
    OUT.mkdir(exist_ok=True)
    for mode in args.modes:
        for profile in args.profiles:
            rows = []
            key = OUT / f"{args.tag}_{mode}_{profile}"
            with ExitStack() as stack:
                series = None
                records = []
                costs = []
                scene = 0
                for i in range(args.count):
                    seed = args.seed + i
                    name = str(
                        np.random.default_rng(args.seed + i // 3).permutation(NAMES)[
                            i % 3
                        ]
                    )
                    if series is None:
                        scene += 1
                        series = Series(stack, models, tracker, profile, args.record)
                    if args.record:
                        series.log = records
                    try:
                        row = series.trial(i + 1, seed, mode, name)
                    except (RuntimeError, ValueError) as exc:
                        row = {
                            "n": i + 1,
                            "seed": seed,
                            "fruit": name,
                            "status": "stopped",
                            "reason": str(exc),
                            "observations": series.observations,
                        }
                    row["scene"] = scene
                    rows.append(row)
                    print(
                        key.name,
                        i + 1,
                        name,
                        row["status"],
                        row.get("reason", ""),
                        row.get("uid", ""),
                        row.get("after_landing_s", ""),
                        row.get("distance", ""),
                        round(folded(row.get("yaw", 0)), 1),
                        flush=True,
                    )
                    key.with_suffix(".json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=1)
                    )
                    costs.extend(series.camera.cost)
                    series.camera.cost.clear()
                    if row["status"] not in ("timeout", "swing"):
                        # Preserve the failure. A new scene gets a new ID and clock.
                        stack.close()
                        series = None
                    else:
                        remove(series.t, name)
                if args.record:
                    stamps, poses, phases, ids, hints, idx = zip(*records)
                    np.savez_compressed(
                        key.with_suffix(".npz"),
                        stamps=stamps,
                        poses=poses,
                        phases=phases,
                        ids=ids,
                        hints=hints,
                        idx=idx,
                    )
                print(
                    "FP ms",
                    np.round(1000 * np.percentile(costs, [50, 95]), 2),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=240900)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["center", "free", "aligned", "soft", "loose"],
        default=["center", "free"],
    )
    parser.add_argument(
        "--profiles", nargs="+", choices=["clean", "noisy", "stress"], default=["noisy"]
    )
    parser.add_argument("--tag", default="trial")
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--record", action="store_true")
    run(parser.parse_args())
