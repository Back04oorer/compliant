"""Single pad, continuous arm state. Only the simulated feeder can move a free body."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import mujoco
import numpy as np

from .produce_continuous import Continuous, Delivery, Feeder, run
from .produce_rhythm import (
    AIM,
    CENTER,
    HALF,
    arc,
    direct,
    jaw_waypoint,
    ppo,
    sample,
    swings,
    toss,
)
from .produce_vision import Tracker


@dataclass
class Toss(Delivery):
    uid: str = ""
    pitch: float = 0.0
    following: str = ""
    transition: int = 0
    impact_xy: list | None = None
    error_cm: float | None = None

    def check(self, table):
        done = super().check(table)
        if self.impact == table.clock:
            xy = table.d.body(self.name).xipos[:2]
            self.impact_xy = xy.tolist()
            self.error_cm = float(np.linalg.norm(xy - AIM) * 100)
        return done


def acquire(tracker, now):
    choices = []
    for name in tracker.ready(now):
        track = tracker.tracks[name]
        xyz, yaw = track.xyza()
        if np.all(abs(xyz[:2] - CENTER) <= HALF + 1e-8) and np.isfinite(yaw):
            choices.append((name, track.uid, (xyz, yaw)))
    return choices[0] if len(choices) == 1 else None


class Relay(Continuous):
    def __init__(self, seed, weights):
        super().__init__(seed)
        self.head = direct.load(weights)
        self.vision = Tracker(None)
        self.width = self.delayed = 0.076
        self.d.ctrl[7:] = self.d.qpos[self.fingers] = [0.038, -0.038]
        mujoco.mj_forward(self.m, self.d)
        self.observe = self.synthetic
        self.last_release = None

    def synthetic(self):
        """Fast validation with the same registration rules, without image inference."""
        item = self.waiting
        if item is None:
            return
        body = self.d.body(item.name)
        mat = np.eye(4)
        mat[:3, 3] = body.xpos
        mat[:3, :3] = body.xmat.reshape(3, 3)
        request = self.vision.request()
        self.vision.accept(
            self.clock * 0.01,
            {
                n: (uid, mat if n == item.name else None)
                for n, (uid, _) in request.items()
            },
            0.0,
        )

    def visual_pose(self, name):
        if name != self.active.name:
            raise ValueError(name)
        return self.lock

    def offer(self, name):
        if name not in ppo.NAMES:
            raise ValueError(name)
        if (
            self.waiting
            or (self.active and not self.active.released)
            or name in self.placements
            or self._blocked()
        ):
            return False
        p = sample(name, self.rng)
        self.placements[name] = p
        toss.Table.place(self, name)
        self.supplied += 1
        self.waiting = Toss(name, self.supplied, self.clock, p.tolist())
        return True

    def _step(self, phase, q, gap):
        measured = -np.diff(self.d.qpos[self.fingers]).item()
        gap = jaw_waypoint(gap, self.width, measured, 0.01, fast_close=True)
        contacts = super()._step(phase, q, gap)
        # Search even on an empty pad. The camera cadence depends on release,
        # never on the simulator telling the policy when the next prop appears.
        if not self.active or self.active.released:
            age = self.clock - (self.last_release.released if self.last_release else 0)
            if age >= 8 and (age - 8) % 5 == 0:
                self.observe()
        if self.waiting and self.clock - self.waiting.placed > 200:
            raise RuntimeError("vision_timeout")
        return contacts

    def transition(self, q, gap, age, choice):
        name, uid, (xyz, yaw) = choice
        goal = np.array([*xyz[:2], 0.171])
        angle = (yaw + np.pi / 2) % np.pi - np.pi / 2
        obs = direct.observation(self, name, "transfer", age, goal, angle, 0)
        next_q, next_gap = direct.decode(self, direct.predict(self.actor, obs))
        delta = (goal - self.d.site_xpos[self.tip]) * 3.0
        features = np.array([1.0, age / 6.0 - 1.0, *delta, angle])
        mix = 1.0 / (1.0 + np.exp(-np.clip(self.head["gate"] @ features, -12, 12)))
        if not self.active.transition:
            self.active.transition = self.clock
            self.active.following = uid
        return q + mix[:7] * (next_q - q), gap + mix[7] * (next_gap - gap)

    def pick_throw(self, name, params):
        # Existing grasp actor, then the exact same sampled-state loop as training.
        yield from islice(super().pick_throw(name, params), 51)
        self.monitor.active = True
        for _, opened, _, _, _, q, gap in swings(self, self.head):
            if opened > 22 and "gate" in self.head and self.active.released:
                choice = acquire(self.vision, self.clock * 0.01)
                if choice:
                    q, gap = self.transition(q, gap, opened - 23, choice)
            yield "swing", q, gap

    def _throw(self, item):
        name = self.target = item.name
        self.monitor = arc.FlightCheck()
        body = self.d.body(name)
        initial_z = body.xpos[2]
        grip = opened = None
        for phase, q, gap in self.pick_throw(name, self.pick_params(name)):
            contacts = self._step(phase, q, gap)
            if phase == "close":
                item.close = self.clock
            if contacts == toss.FINGERS:
                grip = self.clock
                item.lift = max(item.lift, float(body.xpos[2] - initial_z))
            if phase == "swing" and gap == 0.084 and not opened:
                opened = self.clock
                if not grip or opened - grip > 2 or item.lift < 0.10:
                    item.fail("grasp")
            if opened and not contacts and not item.released:
                item.released = self.clock
                item.release_y = float(body.xpos[1])
                item.release_z = float(body.xipos[2])
                axis = self.d.site_xmat[self.tip].reshape(3, 3)[:, 2]
                item.pitch = float(np.degrees(np.arccos(np.clip(-axis[2], -1.0, 1.0))))
                self.vision.release(name)
                self.deliveries.append(item)
                self.last_release = item
            if self.monitor.recontact:
                item.fail("recontact_ms")
            yield
        if not item.released:
            raise RuntimeError("no_release")
        item.finish = self.clock
        self.monitor.active = False
        self.hold = self.d.qpos[self.pos].copy()

    def _run(self):
        while True:
            choice = acquire(self.vision, self.clock * 0.01)
            if not choice:
                self._step("wait", self.hold, 0.084)
                yield
                continue
            name, uid, self.lock = choice
            if not self.waiting or name != self.waiting.name:
                raise RuntimeError("misidentified")
            item = self.active = self.waiting
            self.waiting = None
            item.approach, item.uid = self.clock, uid
            self.vision.grasp(name)
            item.direct_transfer = self.last_release is not None
            self.first = True
            self.above(name)
            self.first = False
            yield from self._reach(
                name, "transfer" if item.direct_transfer else "approach"
            )
            yield from self._throw(item)
            self.active = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--seed", type=int, default=850000)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--video", type=Path)
    p.add_argument("--fp", action="store_true")
    p.add_argument("--view", action="store_true")
    p.add_argument("--manual", action="store_true")
    p.add_argument("--sequence", nargs="+", choices=ppo.NAMES, default=ppo.NAMES)
    args = p.parse_args()
    if args.count < 0 or (args.video and (args.view or not args.count)):
        p.error("Record a finite sequence without --view")
    if args.manual and not args.view:
        p.error("--manual requires --view")
    t = Relay(args.seed, args.weights)
    feed = Feeder(args.sequence, args.count, args.manual)
    with ExitStack() as stack:
        if args.fp:
            from .produce_relay_view import connect

            connect(t, stack)
        frame = None
        if args.view:
            from .produce_continuous_view import display

            frame = stack.enter_context(display(t, feed, None))
        if args.video:
            from .produce_relay_view import recording

            frame = recording(t, stack, args.video)
        for item in run(t, feed, frame):
            print(json.dumps(asdict(item)), flush=True)


if __name__ == "__main__":
    main()
