"""Single-mat supply and continuous 100 Hz pick-and-toss in MuJoCo only."""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import produce_fast as fast, produce_flow as flow, produce_layout as layout
from .produce_flow import arc, direct, ppo, toss

OUT = Path('outputs/produce_continuous_01')
SETTLE = 10  # 100 ms after placing a prop before using its observed pose


@dataclass
class Delivery:
    name: str
    index: int
    placed: int
    placement: list
    approach: int = 0
    close: int = 0
    released: int = 0
    release_y: float = 0.
    release_z: float = 0.
    impact: int = 0
    finish: int = 0
    verified: int = 0
    lift: float = 0.
    rise_m: float = 0.
    travel: float = 0.
    status: str = ''
    direct_transfer: bool = False

    def fail(self, reason):
        if not self.status:
            self.status = reason

    def check(self, table):
        """Observe flight and the same final 250 ms containment window as FastPPO."""
        body = table.d.body(self.name)
        contacts, _ = table.contacts(self.name, check_robot=False)
        if not self.impact:
            if not contacts:
                self.rise_m = max(self.rise_m, float(body.xipos[2]-self.release_z))
            elif contacts & toss.FINGERS:
                # A jaw touch is a failed toss, but not a landing. Keep
                # tracking until the prop separates and falls clear.
                self.fail('recontact')
            else:
                self.impact = table.clock
                self.travel = float(self.release_y-body.xpos[1])
                if any(not c.startswith('tray_') for c in contacts):
                    self.fail('outside')
                elif self.impact-self.released < 9 or self.travel < .065:
                    self.fail('short')
        elif any(not c.startswith('tray_') for c in contacts):
            self.fail('bounce')
        if not self.finish:
            return False
        elapsed = table.clock-self.finish
        if elapsed > fast.AFTER_SWING-fast.TRAY_CHECKS and not toss.contained(*table.bounds(self.name)):
            self.fail('outside')
        if elapsed < fast.AFTER_SWING:
            return False
        if not self.impact or 'tray_base' not in contacts:
            self.fail('unsupported')
        self.status = self.status or 'ok'
        self.verified = table.clock
        return True


class PickSwing(flow.Flow):
    """Shared feedback-driven approach and grasp settings, without physics steps."""
    limited_steps = 0

    def pd_target(self, phase, q, gap):
        if not np.isfinite(q).all() or not np.isfinite(gap) or (q < self.limits[0]).any() or (q > self.limits[1]).any():
            raise RuntimeError('joint_target')
        # Reduce the PD target error during rapid returns. This does not clip
        # measured velocities or replace FastPPO's 1 ms speed checks.
        if phase in ('transfer', 'approach'):
            speed = np.max(abs(self.d.qvel[self.vel]))
            if speed > 3.5:
                scale = max(0., (4.4-speed)/.9)
                actual = self.d.qpos[self.pos]
                q = actual+scale*(q-actual)
                self.limited_steps += 1
        return q

    @staticmethod
    def pick_params(name):
        params = ppo.PRIOR[name].copy()
        if name == 'carrot':
            # Leave extra table clearance when descending directly from a toss.
            params[2] += .003
        return params

    def reach_commands(self, name, phase):
        for i in range(95):
            prompt = 'approach' if i >= 45 else phase
            q, gap = direct.Direct.act(self, name, prompt, i % 45, self.high, self.angle)
            yield prompt, q, gap
            if (not self.settled() and np.linalg.norm(self.d.site_xpos[self.tip]-self.high) < .005
                    and np.max(abs(self.d.qvel[self.vel])) < .45):
                # Briefly hold the measured configuration to let the simulated
                # actuators damp out residual motion. Never bypass settled().
                hold = self.d.qpos[self.pos].copy()
                for _ in range(4):
                    yield 'settle', hold, .084
                    if self.settled():
                        break
            if self.settled():
                return
        raise RuntimeError('unsettled')


class Continuous(PickSwing):
    """Only the prop feeder changes poses. Arm state persists for the whole run."""
    def __init__(self, seed):
        super().__init__()
        self.target = None
        self.learning = False
        self.head = direct.load(flow.INCLINE/'selected.npz')
        self.reset(seed)
        self.home_tip = self.d.site_xpos[self.tip].copy()
        self.placements.clear()
        self.clock = self.supplied = self.completed = self.passed = 0
        self.limited_steps = 0
        self.phase = 'wait'
        self.waiting = self.active = None
        self.deliveries = deque()
        self.results = deque()
        self.hold = self.d.ctrl[:7].copy()
        self.steps = self._run()

    def offer(self, name):
        """Backpressure for a one-place feeder. A busy mesh is never respawned."""
        if name not in ppo.NAMES:
            raise ValueError(name)
        if self.waiting or (self.active and not self.active.released):
            return False
        for item in self.deliveries:
            if not item.impact:
                dropping = not item.rise_m and self.d.joint(item.name+'_free').qvel[2] < 0
                if item.lift < .10 or dropping:
                    return False
        if self._blocked():
            return False
        if any(d.name == name for d in self.deliveries):
            return False
        placement = layout.sample(self.rng, name, {})
        if placement is None:
            return False
        self.placements[name] = placement
        toss.Table.place(self, name)
        self.supplied += 1
        self.waiting = Delivery(name, self.supplied, self.clock, placement.tolist())
        return True

    def _blocked(self):
        # A short throw can roll off the near rim back onto the mat.
        return any(d.impact and (self.d.body(d.name).xipos[1] >= toss.TRAY[3]
                                  or 'grasp_table' in self.contacts(d.name, check_robot=False)[0])
                   for d in self.deliveries)

    def step(self):
        """Advance exactly one 10 ms command including ten physics steps."""
        next(self.steps)

    def _step(self, phase, q, gap):
        self.phase = phase
        q = self.pd_target(phase, q, gap)
        self.tick(q, gap)
        self.clock += 1
        if self.clock % 100 == 0:
            # Bound the fall of unused free bodies parked below the scene.
            for name in ppo.NAMES:
                if name not in self.placements:
                    self.d.joint(name+'_free').qpos[2] = -2.
                    self.d.joint(name+'_free').qvel[:] = 0.
        if (self.d.qpos[self.pos] < self.limits[0]).any() or (self.d.qpos[self.pos] > self.limits[1]).any():
            raise RuntimeError('joint_limit')
        # Only the active prop is allowed to touch the robot.
        contacts, fault = self.contacts(self.active.name if self.active else None)
        if fault:
            raise RuntimeError(fault)
        for item in self.deliveries:
            if item.check(self):
                self.completed += 1
                self.passed += int(item.status == 'ok')
                self.results.append(item)
        while self.deliveries and self.deliveries[0].verified:
            item = self.deliveries.popleft()
            # Model a tray emptied after inspection, before reusing this mesh.
            self.placements.pop(item.name)
            j = self.d.joint(item.name+'_free')
            j.qpos[:3] = [3.+ppo.NAMES.index(item.name), 2., -2.]
            j.qvel[:] = 0.
            mujoco.mj_forward(self.m, self.d)
        return contacts

    def contacts(self, name, *, check_robot=True):
        if name is None:
            return set(), ('collision' if any(a in self.robot or b in self.robot
                                              for a, b in self.d.contact.geom) else None)
        return super().contacts(name, check_robot=check_robot)

    def _reach(self, name, phase):
        for command in self.reach_commands(name, phase):
            self._step(*command)
            yield
        self.hold = self.d.qpos[self.pos].copy()

    def _throw(self, item):
        name = item.name
        self.target = name
        self.monitor = arc.FlightCheck()
        initial_z = self.d.body(name).xpos[2]
        grip = None
        opened = False
        for phase, q, gap in self.pick_throw(name, self.pick_params(name)):
            contacts = self._step(phase, q, gap)
            body = self.d.body(name)
            if phase == 'close':
                item.close = self.clock
            if contacts == toss.FINGERS:
                grip = self.clock
                item.lift = max(item.lift, float(body.xpos[2]-initial_z))
            if phase == 'swing' and gap == .084 and not opened:
                opened = True
                if grip is None or self.clock-grip > 2 or item.lift < .10:
                    item.fail('grasp')
            if opened and not contacts and not item.released:
                item.released = self.clock
                item.release_y = float(body.xpos[1])
                item.release_z = float(body.xipos[2])
                self.deliveries.append(item)
            if self.monitor.recontact:
                item.fail('recontact_ms')
            yield
        if not item.released:
            raise RuntimeError('no_release')
        item.finish = self.clock
        # Preserve the learned follow-through until the prop is below the
        # fingers. The next pose can already be observed during this return.
        self.first = False
        self.above(name)
        for i in range(35):
            if item.impact or self.d.body(name).xipos[2] < self.d.site_xpos[self.tip, 2]-.13:
                break
            self._step('transfer', *direct.Direct.act(self, name, 'transfer', i, self.high, self.angle))
            if self.monitor.recontact:
                item.fail('recontact_ms')
            yield

    def _run(self):
        previous = None
        while True:
            ready = self.waiting and self.clock-self.waiting.placed >= SETTLE
            # Near full extension a direct transfer can leave the redundant
            # wrist in a posture outside the throw policy's training range.
            # Use the normal standby + approach policy for those pickups.
            far = ready and np.linalg.norm(self.waiting.placement[:2]) > .45
            if previous and (not ready or far):
                self.first = False
                self.above(previous)
                if far:
                    self.high = self.home_tip.copy()
                yield from self._reach(previous, 'transfer')
                previous = None
            while not self.waiting or self.clock-self.waiting.placed < SETTLE:
                self._step('wait', self.hold, .084)
                yield
            item = self.active = self.waiting
            self.waiting = None
            item.approach = self.clock
            item.direct_transfer = previous is not None
            self.first = True
            self.above(item.name)
            yield from self._reach(item.name, 'transfer' if previous else 'approach')
            while self._blocked():
                self._step('clear', self.hold, .084)
                yield
            yield from self._throw(item)
            previous = item.name
            self.active = None


class Feeder:
    """One pending manual request may wait for the mat or a reused mesh."""
    def __init__(self, sequence, count=0, manual=False):
        self.sequence = sequence
        self.count = count
        self.auto = not manual
        self.request = None

    def update(self, table):
        if self.count and table.supplied >= self.count:
            return
        if self.request:
            if table.offer(self.request):
                self.request = None
        elif self.auto:
            table.offer(self.sequence[table.supplied % len(self.sequence)])


def run(table, feeder, on_step=None):
    """Yield verified outcomes in order without buffering an infinite session."""
    while not feeder.count or table.completed < feeder.count:
        feeder.update(table)
        table.step()
        if on_step and not on_step(table):
            return
        while table.results:
            yield table.results.popleft()


def main():
    import argparse
    from contextlib import ExitStack
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=0, help='0 for continuous supply')
    parser.add_argument('--seed', type=int, default=620000)
    parser.add_argument('--sequence', nargs='+', choices=ppo.NAMES, default=ppo.NAMES)
    parser.add_argument('--view', action='store_true')
    parser.add_argument('--manual', action='store_true', help='Start with an empty mat and use keys 1/2/3')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--report', type=Path, help='One JSON record per verified prop')
    args = parser.parse_args()
    if args.count < 0 or args.seed < 0:
        parser.error('Expected a nonnegative count and seed')
    if args.video and (args.view or args.manual or not args.count):
        parser.error('Recording requires a finite --count and no interactive viewer')
    table = Continuous(args.seed)
    feeder = Feeder(args.sequence, args.count, args.manual)
    with ExitStack() as stack:
        on_step = None
        if args.view or args.manual or args.video:
            from .produce_continuous_view import display
            on_step = stack.enter_context(display(table, feeder, args.video))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            report = stack.enter_context(args.report.open('x'))
        try:
            for item in run(table, feeder, on_step):
                if args.report:
                    print(json.dumps(dict(seed=args.seed, **asdict(item))), file=report, flush=True)
                print(f'{item.index:04d} {item.name:6s} {item.status:12s} '
                      f'release {item.released*.01:.2f}s   rise {item.rise_m*100:.1f}cm', flush=True)
            if args.video:
                # Record the last verdict with the live arm waiting for supply.
                for _ in range(60):
                    table.step()
                    on_step(table)
        except (RuntimeError, fast.SpeedLimit) as error:
            reason = 'speed' if isinstance(error, fast.SpeedLimit) else str(error)
            raise SystemExit(f'Stopped at tick {table.clock} in {table.phase}: {reason}') from error
        finally:
            print(f'{table.passed}/{table.completed} verified in tray, {table.clock*.01:.2f}s, '
                  f'peak {table.peak:.3f} rad/s', flush=True)


if __name__ == '__main__':
    main()
