"""Single-prop MuJoCo. One direct eight-action policy from closure through follow-through."""
from pathlib import Path
import numpy as np

from . import produce_arc as arc
from . import produce_direct as direct
from . import produce_ppo as ppo
from . import produce_toss as toss

INITIAL = Path('outputs/produce_flow_02')
OUT = Path('outputs/produce_flow_04')
INCLINE = Path('outputs/produce_incline_03')
PRIOR = arc.OUT/'selected.npz'
LIMIT = 100
# Proprioception and elapsed time. No release time, poses of intermediate targets
# or per-fruit action offsets in the execution policy.
CLOCK = np.eye(LIMIT, dtype=np.float32)
OBS = 32 + LIMIT
SIGMA = np.array([.021, .024, .019, .021, .013, .018, .014, .012], np.float32)
GROUPS = np.eye(4, dtype=np.float32)


def elevation(v):
    """Elevation of the measured velocity above the table, in degrees."""
    return np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))


def carry_profile(v):
    """Shallow travel excludes nearly stationary horizontal motion."""
    horizontal = np.hypot(v[:, 0], v[:, 1])
    angle = elevation(v)
    moving = horizontal >= .15
    shallow = moving & (angle < 20.)
    return horizontal, angle, moving, shallow


def carry_metrics(v):
    """Distance along the table plane, and the lower tail of the elevation angles."""
    horizontal, angle, moving, shallow = carry_profile(v)
    return dict(shallow_ms=round(shallow.sum()*toss.DT*1000),
                shallow_cm=float(horizontal[shallow].sum()*toss.DT*100),
                min_angle_deg=float(angle[moving].min()) if moving.any() else 0.,
                low_angle_deg=float(np.percentile(angle[moving], 10)) if moving.any() else 0.,
                horizontal_cm=float(horizontal.sum()*toss.DT*100))


def incline_cost(v):
    # Penalize distance carried at insufficient slope, smoothly across the
    # evaluation threshold. Includes sideways travel in both directions.
    horizontal = np.hypot(v[0], v[1])
    return max(0., .78*horizontal - v[2]) + .18*max(0., horizontal-.8)


def state(t, age, opened):
    d = t.d
    x = np.empty(OBS, np.float32)
    x[:4] = GROUPS[t.group]
    x[4:11] = (d.qpos[t.pos]-t.home)*2
    x[11:18] = d.qvel[t.vel]*.6
    x[18:21] = (d.site_xpos[t.tip]-[-.41, -.12, .14])*6
    x[21:27] = d.site_xmat[t.tip].reshape(3, 3)[:2].ravel()
    x[27:32] = ((t.width-.05)/.025, (-np.diff(d.qpos[t.fingers]).item()-.05)/.025,
                age/40.-1., opened/12., float(opened > 0))
    x[32:] = CLOCK[age]
    return x


def predict(policy, x):
    for i in (0, 2, 4, 6):
        x = policy[f'{i}.weight']@x + policy[f'{i}.bias']
        if i != 6:
            x = x/(1.+np.exp(-np.clip(x, -50., 50.)))
    return x


class Measured(arc.Arc):
    """Identical timing and motion diagnostics on both policies."""
    def reset(self, seed):
        super().reset(seed)
        self.motion = []
        self.release_tick = None
        self.previous_tip = None
        self.held_com = []
        self.monitor = arc.FlightCheck()

    def observe_flight(self, table, name, phase):
        active = phase in ('lift', 'align', 'swing') and not self.released
        tip = self.d.site_xpos[self.tip].copy()
        if active:
            velocity = (tip-self.previous_tip)/toss.DT
            self.motion.append(velocity)
        # Separate check on the carried prop, never part of the actor input.
        if not self.learning:
            if phase == 'close':
                self.held_com[:] = [self.d.body(name).xipos.copy()]
            if active:
                self.held_com.append(self.d.body(name).xipos.copy())
        self.previous_tip = tip
        super().observe_flight(table, name, phase)
        if active and self.released:
            self.release_tick = len(self.motion)

    def trial(self, *args, **kwargs):
        row, batch, _ = super().trial(*args, **kwargs)
        if self.monitor.recontact and row['status'] == 'ok':
            row.update(status='recontact_ms', arc=False)
        if row['status'] == 'ok' and (row['lift'] < .10 or self.release_tick is None):
            row.update(status='grasp', arc=False)
        if self.release_tick:
            v = np.array(self.motion)
            row.update(carry_metrics(v))
            if not self.learning:
                fruit = np.diff(self.held_com, axis=0)/toss.DT
                row['fruit'] = carry_metrics(fruit)
            speed = np.linalg.norm(v[3:] if len(v) > 3 else v, axis=1)
            row.update(close_to_release_ms=10*self.release_tick,
                       slow_ms=int(10*np.sum(speed < .15)),
                       simultaneous_ms=int(10*np.sum((v[:, 2] > .08) & (v[:, 1] < -.12))),
                       flat_ms=int(10*np.sum(v[3:, 2] < .05)),
                       min_speed=round(float(speed.min()), 4),
                       path_m=float(np.linalg.norm(v, axis=1).sum()*.01),
                       descent_mm=float(-10*np.minimum(v[:, 2], 0).sum()))
        return row, batch


class Flow(Measured):
    """Use the previous actor for picking and return only. No intermediate pose."""
    incline = False

    def observe_flight(self, table, name, phase):
        held = not self.released
        super().observe_flight(table, name, phase)
        if phase != 'swing' or not self.learning:
            return
        costs = direct.costs(self.speeds, self.monitor.accel, self.monitor.torque)
        self.penalties += costs
        reward = -.6*costs.sum()
        if held:
            v = self.motion[-1]
            speed = np.linalg.norm(v)
            reward -= .012
            if self.incline:
                reward -= 1.25*incline_cost(v)
            if len(self.motion) > 3:
                # Favor a sustained diagonal sweep over lifting, braking then restarting.
                reward -= .36*max(0., 1.-speed/.45)**2
                reward -= .075*np.clip(1.-v[2]/.16, 0., 3.)
                reward += .05*np.clip(-v[1]/.35, 0., 1.)*np.clip(v[2]/.18, 0., 1.)
                reward -= .03*min(3., np.linalg.norm(v-self.motion[-2])**2/.01)
            if self.released:
                reward += 1.5*np.exp(-((self.launch-1.16)/.30)**2)
        self.batch[-1][3] += float(reward)

    def commands(self, name, params):
        self.above(name)
        for i in range(80):
            yield 'approach', *direct.Direct.act(self, name, 'approach', i, self.high, self.angle)
            if self.settled():
                break
        self.first = False
        yield from self.pick_throw(name, params)
        self.above(name)
        for i in range(80):
            yield 'transfer', *direct.Direct.act(self, name, 'transfer', i, self.high, self.angle)
            if self.settled() and 'tray_base' in self.contacts(name)[0]:
                break
        self.post = i+1

    def pick_throw(self, name, params):
        """Run from above the selected prop through the end of the learned swing."""
        xyz, yaw = ppo.pose(self, name)
        dx, dy, dz = params[:3]
        c, s = np.cos(yaw), np.sin(yaw)
        center = xyz+[c*dx-s*dy, s*dx+c*dy, dz]
        center[1] = max(center[1], -.179)
        for phase, ticks in [('descend', 23), ('close', 28)]:
            for i in range(ticks):
                yield phase, *direct.Direct.act(self, name, phase, i, center, self.angle)
        self.monitor.active = True
        opened = 0
        for i in range(LIMIT):
            x = state(self, i, opened)
            mean = predict(self.head, x)
            action = mean
            if self.learning:
                action = mean + self.rand.standard_normal(8).astype(np.float32)*SIGMA
                self.batch.append([x, action, mean, 0.])
            q, gap = direct.decode(self, action)
            if opened or gap == .084:
                opened += 1
            yield 'swing', q, gap
            # The actor controls both release and the follow-through. The same
            # post-open window as Arc determines when to resume standby.
            if opened >= 22:
                break
        self.timing = dict(flow_ticks=i+1, open_tick=i+1-opened if opened else None)


class WarmStart(arc.Arc):
    """Generate simulation labels from the preceding PPO. Training initialization only."""
    def commands(self, name, params):
        self.labels = []
        opened = 0
        for phase, q, gap in super().commands(name, params):
            if phase in ('lift', 'align', 'swing'):
                if phase == 'lift':
                    if len(self.labels) >= 10:
                        continue
                    goal = .75*self.high+.25*self.throw_start(name, self.group == 2, 0.)
                    goal[2] -= .04
                    q, gap = self.act(name, phase, len(self.labels), goal, .75*self.angle)
                if phase == 'align':
                    if len(self.labels) >= 33:
                        continue
                    goal = self.throw_start(name, self.group == 2, 0.)
                    goal[2] -= .018
                    q, gap = self.act(name, phase, len(self.labels)-10, goal, 0.)
                x = state(self, len(self.labels), opened)
                action = direct.encode(self, q, gap)
                self.labels.append(np.concatenate([x, action]))
                if opened or gap == .084:
                    opened += 1
                # Perturbed states teach the new policy how to recover.
                q, gap = direct.decode(self, action+self.noise*self.rand.standard_normal(8)*SIGMA)
                phase = 'swing'
            yield phase, q, gap
