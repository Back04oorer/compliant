"""MuJoCo only. Train and evaluate short tosses from a continuously replenished table."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import produce_demo, produce_layout

NAMES = ('banana', 'carrot', 'lemon')
LANES = (-.160, -.017, .126)
FINGERS = {'gripper_link1', 'gripper_link2'}
# local grasp xyz, commanded width (m), yaw sweep (rad), duration and opening onset (s)
INITIAL = {name: [*params['offset'], params['closed'], .785, .45, .265]
           for name, params in dict(produce_demo.MOTION, lemon=dict(offset=(0, 0, 0), closed=.056)).items()}
SCALE = np.array([.006, .002, .0015, .002, .065, .045, .045])
TRAY = (-.61, -.055, -.655, -.276)
DT = .01


def scene(lanes=False):
    root = produce_demo.scene()
    world = root.find('worldbody')
    x0, x1, y0, y1 = TRAY
    x, y, w, h = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2
    for name, pos, size in [
        ('base', (x, y, .006), (w, h, .004)),
        ('west', (x0-.005, y, .042), (.005, h, .04)),
        ('east', (x1+.005, y, .042), (.005, h, .04)),
        ('south', (x, y0-.005, .042), (w+.01, .005, .04)),
        ('north', (x, y1+.005, .042), (w+.01, .005, .04)),
    ]:
        ET.SubElement(world, 'geom', name='tray_'+name, type='box', pos=' '.join(map(str, pos)),
                      size=' '.join(map(str, size)), contype='1', conaffinity='12',
                      rgba='.18 .26 .39 1' if name == 'base' else '.54 .69 .82 1')
    if lanes:
        for i, ly in enumerate(LANES):
            ET.SubElement(world, 'geom', name=f'lane_{i}', type='box', pos=f'-.415 {ly} .0021',
                          size='.157 .063 .0001', contype='0', conaffinity='0', rgba='.23 .57 .5 1')
    else:
        x, y = produce_layout.CENTER
        w, h = produce_layout.HALF
        ET.SubElement(world, 'geom', name='shared_mat', type='box', pos=f'{x} {y} .0021',
                      size=f'{w} {h} .0001', contype='0', conaffinity='0', rgba='.23 .57 .5 1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def smooth(t):
    return t*t*(3-2*t)


def contained(lo, hi):
    x0, x1, y0, y1 = TRAY
    # Allow up to 0.5 mm of soft contact penetration against a wall.
    tol = .0005
    return bool(x0-tol <= lo[0] and hi[0] <= x1+tol and y0-tol <= lo[1] and hi[1] <= y1+tol)


class Table:
    jaw_step = .0016

    def __init__(self, lanes=False):
        self.legacy = lanes
        m = self.m = scene(lanes)
        self.d, self.ref = mujoco.MjData(m), mujoco.MjData(m)
        self.tip = m.site('jaw_center').id
        arm = m.actuator_trnid[:7, 0]
        self.pos, self.vel = m.jnt_qposadr[arm], m.jnt_dofadr[arm]
        self.fingers = m.jnt_qposadr[m.actuator_trnid[7:, 0]]
        self.limits = m.jnt_range[arm].T
        self.home = m.numeric('home_joints').data.copy()
        self.jac = np.empty((6, m.nv))
        self.robot = set(np.flatnonzero(m.geom_contype == 8))
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.parts = {name: set(np.flatnonzero((m.geom_bodyid == m.body(name).id)
                                               & (m.geom_contype == 4))) for name in NAMES}
        self.vertices = {}
        for geom in set.union(*self.parts.values()):
            mesh = m.mesh(m.geom_dataid[geom])
            k = mesh.vertadr[0]
            self.vertices[geom] = m.mesh_vert[k:k+mesh.vertnum[0]]
        m.actuator_biasprm[7:, 2] = -m.actuator_gainprm[7:, 0]*.076
        self.frame = None
        self.pose_bias = np.zeros(3)

    def feed(self, name):
        """Replace one prop, leaving the rest of the live scene untouched."""
        if self.legacy:
            yaw = self.rng.uniform(-.16, .16)
            x = self.rng.uniform(-.442, -.388)
            y = LANES[self.lanes[name]]+self.rng.uniform(-.008, .008)
            self.placements[name] = np.array([x, y, yaw])
        else:
            # Other props keep their reserved footprints. A tight layout always
            # has at least the previous verified position available for reuse.
            for _ in range(5):
                pose = produce_layout.sample(self.rng, name, self.placements)
                if pose is not None:
                    self.placements[name] = pose
                    break
        self.place(name)

    def place(self, name):
        x, y, yaw = self.placements[name]
        j = self.d.joint(name+'_free')
        z = self.m.qpos0[self.m.joint(name+'_free').qposadr[0]+2]
        j.qpos[:] = [x, y, z+.003, np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        j.qvel[:] = 0.
        mujoco.mj_forward(self.m, self.d)

    def reset(self, seed):
        m, d = self.m, self.d
        self.rng = np.random.default_rng(seed)
        self.pose_bias[:] = 0.
        mujoco.mj_resetData(m, d)
        order = self.rng.permutation(NAMES).tolist()
        self.lanes = {name: i for i, name in enumerate(order)} if self.legacy else {}
        self.placements = {}
        self.width = self.delayed = .084
        d.ctrl[:] = np.r_[self.home, .042, -.042]
        d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = d.ctrl
        if self.legacy:
            for name in order:
                self.feed(name)
        else:
            for _ in range(100):
                self.placements.clear()
                for name in order:
                    pose = produce_layout.sample(self.rng, name, self.placements)
                    if pose is None:
                        break
                    self.placements[name] = pose
                else:
                    break
            if len(self.placements) != len(NAMES):
                raise RuntimeError('No feasible three-prop layout')
            for name in order:
                self.place(name)
        mujoco.mj_step(m, d, nstep=750)
        mujoco.mj_forward(m, d)

    def solve(self, goal, yaw):
        m, r, tip = self.m, self.ref, self.tip
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[-c, -s, 0], [-s, c, 0], [0, 0, -1]])
        for _ in range(14):
            mujoco.mj_fwdPosition(m, r)
            current = r.site_xmat[tip].reshape(3, 3)
            err = np.r_[goal-r.site_xpos[tip], .5*np.cross(current.T, rot.T).sum(axis=0)]
            if np.linalg.norm(err) < 1e-5:
                return r.qpos[self.pos].copy()
            mujoco.mj_jacSite(m, r, self.jac[:3], self.jac[3:], tip)
            dq = np.linalg.lstsq(self.jac[:, self.vel], err, rcond=1e-6)[0]
            r.qpos[self.pos] = np.clip(r.qpos[self.pos]+dq, *self.limits)
        raise ValueError('unreachable')

    def plan(self, name, params):
        dx, dy, dz, width, sweep, duration, onset = params
        d, r = self.d, self.ref
        r.qpos[:] = d.qpos
        r.qpos[self.pos] = d.ctrl[:7]
        mujoco.mj_fwdPosition(self.m, r)
        start = r.site_xpos[self.tip].copy()
        rot = d.body(name).xmat.reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])+self.pose_bias[2]
        c, s = np.cos(yaw), np.sin(yaw)
        center = d.body(name).xpos + [c*dx-s*dy, s*dx+c*dy, dz]
        center[:2] += self.pose_bias[:2]
        reversed_carrot = not self.legacy and name == 'carrot' and c < 0.
        if not self.legacy:
            # Offset follows the body, but the jaws are symmetric under a half turn.
            yaw = (yaw+np.pi/2) % np.pi-np.pi/2
        high = np.r_[center[:2], .171]
        # The long end of a reversed carrot needs more clearance over the tray rim.
        ready = np.array([-.411, -.070, .212 if reversed_carrot else .171])
        angle = 0.
        for phase, steps, goal, theta, gap in [
                ('approach', 58, high, yaw, .084), ('descend', 57, center, yaw, .084),
                ('close', 49, center, yaw, width), ('lift', 62, high, yaw, width),
                ('align', 57, ready, 0., width)]:
            for i in range(1, steps+1):
                u = smooth(i/steps)
                if phase != 'close':
                    q = self.solve(start+u*(goal-start), angle+u*(theta-angle))
                yield phase, q, gap
            start, angle = goal, theta
        base = q.copy()
        steps = round(duration/DT)
        for i in range(1, steps+1):
            q = base.copy()
            q[0] += sweep*smooth(i/steps)
            yield 'swing', q, .084 if i*DT >= onset else width
        for _ in range(24):
            yield 'follow', q, .084
        for i in range(1, 75):
            yield 'return', q+smooth(i/74)*(self.home-q), .084
        for _ in range(25):
            yield 'wait', self.home, .084

    def tick(self, q, gap):
        d = self.d
        d.ctrl[:7] = q
        self.width += np.clip(gap-self.width, -self.jaw_step, self.jaw_step)
        d.ctrl[7:] = [self.delayed/2, -self.delayed/2]
        self.delayed = self.width
        self.advance()

    def advance(self):
        mujoco.mj_step(self.m, self.d, nstep=10)

    def contacts(self, name, *, check_robot=True):
        touched = set()
        for i, (a, b) in enumerate(self.d.contact.geom):
            if b in self.parts[name]:
                a, b = b, a
            if a in self.parts[name]:
                addr = self.d.contact.efc_address[i]
                if addr >= 0 and self.d.efc_force[addr] > 1e-5:
                    touched.add(self.names[b])
            elif check_robot and (a in self.robot or b in self.robot):
                return touched, 'collision'
        return touched, None

    def bounds(self, name):
        d = self.d
        vertices = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                              for g, v in self.vertices.items() if g in self.parts[name]])
        return vertices.min(0), vertices.max(0)

    def at_destination(self, row):
        row['home_error'] = float(np.max(abs(self.d.qpos[self.pos]-self.home)))
        return row['home_error'] <= .03

    def commands(self, name, params):
        return self.plan(name, params)

    def cycle(self, name, params, refill=None):
        d = self.d
        before = d.time
        start = d.body(name).xpos.copy()
        row = dict(name=name, lane=self.lanes.get(name), start=start.tolist(), status='miss',
                   lift=0., flight=0., travel=0., score=0.)
        if not self.legacy:
            row['placement'] = self.placements[name].tolist()
        opened = airborne = landed = False
        last_grip = release = None
        for phase, q, gap in self.commands(name, params):
            if (q < self.limits[0]).any() or (q > self.limits[1]).any():
                row['status'] = 'joint_target'
                break
            if refill and phase in ('align', 'swing', 'follow', 'return'):
                refill()
            self.tick(q, gap)
            if self.frame:
                self.frame(self, name, phase)
            contacts, fault = self.contacts(name)
            if (d.qpos[self.pos] < self.limits[0]).any() or (d.qpos[self.pos] > self.limits[1]).any():
                fault = 'joint_limit'
            if fault:
                row['status'] = fault
                break
            xyz = d.body(name).xpos
            if contacts == FINGERS:
                last_grip = d.time
                row['lift'] = max(row['lift'], float(xyz[2]-start[2]))
            if phase == 'align' and (last_grip is None or d.time-last_grip > .025 or row['lift'] < .10):
                row['status'] = 'grasp'
                break
            if phase == 'swing' and gap == .084 and not opened:
                if last_grip is None or d.time-last_grip > .025:
                    row['status'] = 'slip'
                    break
                opened = True
            if opened and not contacts and not airborne:
                airborne = True
                release = (d.time, xyz.copy())
                row['release'] = xyz.tolist()
            if airborne and not landed and contacts:
                if contacts & FINGERS:
                    row['status'] = 'recontact'
                    break
                landed = True
                row['flight'] = round(d.time-release[0], 3)
                row['travel'] = float(release[1][1]-xyz[1])
                row['impact'] = xyz.tolist()
                if not all(x.startswith('tray_') for x in contacts):
                    row['status'] = 'outside'
                    break
            if landed and any(not x.startswith('tray_') for x in contacts):
                row['status'] = 'bounce'
                break
            if landed and phase == 'wait':
                lo, hi = self.bounds(name)
                if not contained(lo, hi):
                    row['status'] = 'outside'
                    break
        else:
            if not self.at_destination(row) or abs(np.diff(d.qpos[self.fingers]).item()+.084) > .003:
                row['status'] = 'return'
            elif landed and row['flight'] >= .09 and row['travel'] >= .065 and 'tray_base' in contacts:
                row['status'] = 'ok'
        row['elapsed'] = round(d.time-before, 3)
        row['end'] = d.body(name).xpos.tolist()
        row['score'] = float(min(row['lift']/.13, 1.) + min(row['travel']/.15, 1.)
                             + 4*(row['status'] == 'ok') - 4*np.linalg.norm(
                                 np.array(row.get('impact', row['end']))[:2]-[-.31, -.445]))
        return row


def init_worker(lanes=False):
    global table
    table = Table(lanes)


def trial(job):
    name, vector, seed = job
    table.reset(seed)
    return table.cycle(name, vector)


def train(pool, out, seed, generations=5, population=16, layouts=5):
    """Cross-entropy method. Each candidate sees the same layouts as its peers."""
    rng = np.random.default_rng(seed)
    policy = {}
    history = []
    for name in NAMES:
        center = np.array(INITIAL[name])
        mean, std = center, SCALE
        best = center
        for g in range(generations):
            candidates = rng.normal(mean, std, (population, len(mean)))
            candidates[0] = best
            candidates[1] = mean
            candidates = np.clip(candidates, center-2*SCALE, center+2*SCALE)
            candidates[:, 6] = np.clip(candidates[:, 6], .44*candidates[:, 5], .68*candidates[:, 5])
            candidates[:, 5:] = np.round(candidates[:, 5:], 2)
            seeds = range(seed+g*layouts, seed+(g+1)*layouts)
            rows = list(pool.map(trial, [(name, v, s) for v in candidates for s in seeds]))
            scores = np.array([r['score'] for r in rows]).reshape(population, layouts)
            elite = candidates[np.argsort(-scores.mean(axis=1))[:population//4]]
            best = elite[0]
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), SCALE*.18)
            history.append(dict(name=name, generation=g, candidates=candidates.tolist(),
                                rows=rows, selected=best.tolist()))
            print(name, g, sum(r['status']=='ok' for r in rows), '/', len(rows), best, flush=True)
            (out/'train.json').write_text(json.dumps(history))
        policy[name] = best.tolist()
    (out/'policy.json').write_text(json.dumps(policy, indent=2))
    return policy


def mixed_order(seed):
    rng = np.random.default_rng(seed+8128)
    last = None
    while True:
        order = rng.permutation(NAMES).tolist()
        if order[0] == last:
            order.reverse()
        yield from order
        last = order[-1]


def session(t, policy, seed, count, error_mm=0.):
    t.reset(seed)
    noise = np.random.default_rng(seed+97531)
    order = mixed_order(seed)
    for i in itertools.islice(itertools.count(), count):
        name = next(order)
        if error_mm:
            direction = noise.uniform(-np.pi, np.pi)
            t.pose_bias[:2] = error_mm*.001*np.array([np.cos(direction), np.sin(direction)])
            t.pose_bias[2] = noise.choice([-1., 1.])*np.deg2rad(3.)
        row = t.cycle(name, policy[name])
        if error_mm:
            row['pose_bias'] = t.pose_bias.tolist()
        yield dict(row, seed=seed, index=i+1)
        if row['status'] != 'ok':
            return
        if count is None or i+1 < count:
            t.feed(name)


def batch(job):
    return list(session(table, *job))


def evaluate(pool, policy, seeds, count, error_mm=0.):
    runs = list(pool.map(batch, [(policy, seed, count, error_mm) for seed in seeds]))
    rows = [r for run in runs for r in run]
    good = [r for r in rows if r['status'] == 'ok']
    summary = dict(requested=count*len(runs), attempted=len(rows), passed=len(good),
                   sessions=len(runs), completed=sum(run[-1]['status']=='ok' for run in runs),
                   per_prop={name: [sum(r['name']==name for r in data) for data in (good, rows)]
                             for name in NAMES},
                   medians={key: float(np.median([r[key] for r in good])) if good else None
                            for key in ('elapsed', 'travel', 'flight', 'lift')})
    print(json.dumps(summary), flush=True)
    return dict(summary=summary, rows=rows)


def camera(cam):
    cam.lookat[:] = [-.34, -.19, .065]
    cam.distance, cam.azimuth, cam.elevation = 1.14, 14, -55


def video(policy, path, seed, count, lanes=False, *, table=None, rollout=session):
    import subprocess
    import sys

    path.parent.mkdir(parents=True, exist_ok=True)
    exe = Path(sys.executable).with_name('ffmpeg')
    t = table if table is not None else Table(lanes)
    cam = mujoco.MjvCamera()
    camera(cam)
    args = [str(exe) if exe.exists() else 'ffmpeg', '-loglevel', 'error', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', '960x720', '-r', '25', '-i', '-', '-c:v', 'libx264',
            '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(path)]
    frame = 0
    with mujoco.Renderer(t.m, 720, 960) as renderer, subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        def record(t, name, phase):
            nonlocal frame
            if frame % 4 == 0:
                renderer.update_scene(t.d, camera=cam)
                proc.stdin.write(renderer.render().tobytes())
            frame += 1

        t.frame = record
        for row in rollout(t, policy, seed, count):
            print(json.dumps(row), flush=True)
    if proc.returncode:
        raise RuntimeError('FFmpeg encoding failed')
    return row['status'] == 'ok'


def manual_session(t, policy, seed, requests):
    """The operator can enqueue arbitrary sequences, including repeated props."""
    t.reset(seed)

    def park(name):
        # Off-camera storage on the far side of the table.
        joint = t.d.joint(name+'_free')
        z = t.m.qpos0[t.m.joint(name+'_free').qposadr[0]+2]
        joint.qpos[:] = [.24, LANES[NAMES.index(name)], z+.003, 1, 0, 0, 0]
        joint.qvel[:] = 0.
        mujoco.mj_forward(t.m, t.d)

    for name in NAMES:
        park(name)
    ready = {}

    def refill():
        # The active prop remains reserved until the tray check has passed.
        for name in dict.fromkeys(requests):
            if name not in ready:
                t.feed(name)
                ready[name] = t.d.time+.75

    index = 0
    while True:
        refill()
        if not requests or t.d.time < ready[requests[0]]:
            t.tick(t.home, .084)
            if t.frame:
                t.frame(t, requests[0] if requests else '', 'settling' if requests else 'idle')
            continue
        name = requests.popleft()
        row = t.cycle(name, policy[name], refill)
        index += 1
        yield dict(row, seed=seed, index=index)
        if row['status'] != 'ok':
            return
        del ready[name]
        park(name)


def preview(policy, seed, manual, lanes=False, *, table=None, rollout=session):
    from collections import deque
    from queue import SimpleQueue
    import time
    import mujoco.viewer as viewer

    class Closed(Exception):
        pass

    t = table if table is not None else Table(lanes)
    requests = deque()
    keys = SimpleQueue()
    shortcuts = dict(zip(map(ord, 'BCL'), NAMES))
    hints = 'B banana   C carrot   L lemon' if manual else 'Automatic refill'
    if table is not None:
        hints = type(t).__name__+'    '+hints
    if not lanes:
        hints += '    Shared 30 x 40 cm'
    # Keep GUI synchronization and mouse interactions out of the physical trial.
    display = mujoco.MjData(t.m)
    with viewer.launch_passive(t.m, display, key_callback=keys.put, show_left_ui=False,
                               show_right_ui=False) as window:
        camera(window.cam)
        start = time.monotonic()
        paused = False
        done = 0
        label = None

        def frame(t, name, phase):
            nonlocal paused, start, label
            while window.is_running():
                while not keys.empty():
                    key = keys.get()
                    if key == 32:
                        paused = not paused
                        start = time.monotonic()-(t.d.time-.75)
                    if manual and key in shortcuts:
                        requests.append(shortcuts[key])
                current = (paused, done, name, len(requests))
                # set_texts waits on the render thread. Only refresh on an event.
                if current != label:
                    text = f'{hints}    Space pause\n{done} caught    {name or "idle"}'
                    if manual:
                        text += f'    queued {len(requests)}'
                    window.set_texts((None, None, 'Paused' if paused else 'NERO   /   MuJoCo', text))
                    label = current
                display.qpos[:] = t.d.qpos
                display.time = t.d.time
                # Geometry is static. Avoid syncing meshes and model arrays every tick.
                window.sync(state_only=True)
                if not paused:
                    time.sleep(max(0., start+(t.d.time-.75)-time.monotonic()))
                    return
                time.sleep(.03)
            raise Closed

        t.frame = frame
        stream = manual_session(t, policy, seed, requests) if manual else rollout(t, policy, seed, None)
        try:
            for row in stream:
                print(json.dumps(row), flush=True)
                if row['status'] != 'ok':
                    return False
                done += 1
        except Closed:
            return True


def main():
    import multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--train', action='store_true', help='Fit a new policy in --out')
    modes.add_argument('--evaluate', action='store_true', help='Compare the policy to untrained parameters')
    modes.add_argument('--stress', action='store_true', help='Independent picks with XY and yaw bias')
    modes.add_argument('--view', action='store_true', help='Continuous automatic refill')
    modes.add_argument('--manual', action='store_true', help='Queue items with B, C, L in MuJoCo')
    modes.add_argument('--video', type=Path, help='Save a finite session to MP4')
    parser.add_argument('--policy', type=Path, default=Path(__file__).with_suffix('.json'))
    parser.add_argument('--out', type=Path, default=Path('outputs/produce_toss'))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--count', type=int, help='Items per finite session')
    parser.add_argument('--sessions', type=int, default=12)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--lanes', action='store_true', help='Reproduce the original three-lane experiment')
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (19200 if args.train else 30000)
    count = args.count if args.count is not None else (30 if args.evaluate else 6)
    if min(count, args.sessions, args.workers) < 1 or seed < 0:
        parser.error('Expected positive counts and nonnegative seed')
    if args.count and (args.manual or args.view or args.train or args.stress):
        parser.error('--count is only for finite sessions')
    policy = None if args.train else json.loads(args.policy.read_text())
    if policy is not None:
        for name in NAMES:
            params = np.asarray(policy[name], dtype=float)
            if params.shape != (7,) or not np.isfinite(params).all():
                parser.error(f'Invalid parameters for {name}')
            if not (0 < params[3] < .084 and 0 < params[4] < 1 and 0 < params[6] < params[5] < 1):
                parser.error(f'Invalid grasp or toss range for {name}')
    if args.train or args.evaluate or args.stress:
        args.out.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.lanes,),
                                 mp_context=mp.get_context('spawn')) as pool:
            if args.train:
                train(pool, args.out, seed)
            elif args.stress:
                seeds = range(seed, seed+args.sessions)
                for mm in (0, 2, 5, 10, 15):
                    report = evaluate(pool, policy, seeds, 1, mm)
                    (args.out/f'bias_{mm}mm.json').write_text(json.dumps(report))
            else:
                for label, params in [('candidate', policy), ('baseline', INITIAL)]:
                    report = evaluate(pool, params, range(seed, seed+args.sessions), count)
                    (args.out/f'{label}.json').write_text(json.dumps(report))
        return True
    if args.manual or args.view:
        return preview(policy, seed, args.manual, args.lanes)
    if args.video:
        return video(policy, args.video, seed, count, args.lanes)
    for row in session(Table(args.lanes), policy, seed, count):
        print(json.dumps(row), flush=True)
    return row['status'] == 'ok'


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
