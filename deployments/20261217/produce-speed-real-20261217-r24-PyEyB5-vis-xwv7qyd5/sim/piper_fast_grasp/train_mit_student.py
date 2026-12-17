"""Train from fresh MIT demonstrations, aggregate learner states and audit frozen models."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .mit_student import (D435_CUBE, FEATURES, FIT_SHA256, MAX_STEPS, PROFILE, URDF, MitStudent,
                          DEFAULT_HZ, DEFAULT_SCENE, MIT_SCENES, TRIAL_SECONDS, checked_hz, digest, load, network)
from .deadline_env import SteadyCubeEnv
from .run_record import record_run, write_json, write_status
from .student_trial import jaw_gap_limit, mit_waypoint
from .timed_eval import timings


class Plant(SteadyCubeEnv):
    gravity_compensated = True
    jaw_delay = 0
    episode_steps = MAX_STEPS

    def __init__(self, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE, *, gripper_config=None):
        self.scene_name = scene_name
        self.scene = MIT_SCENES[scene_name]
        if gripper_config is not None:
            self.gripper_config = gripper_config
        self.control_hz = checked_hz(control_hz)
        self.episode_steps = TRIAL_SECONDS*self.control_hz
        super().__init__()
        self.metadata = dict(self.metadata, render_fps=self.control_hz)

    def reset(self, *, seed=None, options=None):
        self.jaw_queue = deque([.076]*self.jaw_delay)
        self.samples = []
        self.close_s = None
        self.top_touch = False
        self.bias = np.zeros(2)
        obs, info = super().reset(seed=seed, options=options)
        if options and 'bias_xy' in options:
            self.bias = np.asarray(options['bias_xy'], dtype=float)
        else:
            angle = self.np_random.uniform(-np.pi, np.pi)
            self.bias = self.np_random.uniform(0, .010)*np.array([np.cos(angle), np.sin(angle)])
        return obs, info

    @property
    def q(self):
        return self.data.qpos[self.qa]

    @property
    def width(self):
        return float(-np.diff(self.data.qpos[self.fingers])[0])

    def feedback(self):
        return self.q, float(np.clip(self.width, 0., .1))

    def _contacts(self):
        grip, supported, load = super()._contacts()
        center = self.data.body(self.box_body).xpos.copy()
        if not self.top_touch and self.first_grasp_s is None:
            for contact in self.data.contact:
                if self.box not in (contact.geom1, contact.geom2):
                    continue
                other = contact.geom2 if contact.geom1 == self.box else contact.geom1
                if (other in self.pads and contact.dist <= 0
                        and contact.pos[2] > center[2]+.012 and abs(contact.frame[2]) > .85):
                    self.top_touch = True
                    break
        axes = self.data.site_xmat[self.tip].reshape(3, 3)
        relative = axes.T @ (center - self.data.site_xpos[self.tip])
        self.samples.append((self.data.time-self.start_time, grip and not supported, center, relative))
        return grip, supported, load

    def step(self, action):
        # Timing diagnostics only. Never require an opening or a particular order.
        if self.close_s is None and self.target[7] < self.width-.002:
            self.close_s = self.steps*self.period
        obs, reward, term, trunc, info = super().step(action)
        if self.finish_s is not None:
            self.done = term = True
        return obs, reward, term, trunc, info

    def jaw_goal(self):
        if self.jaw_delay:
            self.jaw_queue.append(self.target[7])
            return self.jaw_queue.popleft()/2
        return self.target[7]/2

    def delayed_gripper(self, tau_ms=78, delay_steps=2):
        """Approximate the Dec 14 free-closing transient, not a force calibration."""
        self.jaw_delay = delay_steps
        gains = self.model.actuator_gainprm[self.jaws, 0]
        self.model.actuator_biasprm[self.jaws, 2] = -gains*tau_ms/1000

    def _action_goal(self, action):
        # Hold the acknowledged IK target without extrapolating q.
        self.reference.qpos[self.qa] = self.target[:7]
        return self.jaw_goal()


def complete(row):
    return (row['stationary_finish_s'] is not None and not row['blocked']
            and not row['table'] and not row['top_touch'])


def summary(rows):
    def median(key, group=rows):
        values = [r[key] for r in group if r[key] is not None]
        return float(np.median(values)) if values else None

    good = [r for r in rows if complete(r)]
    return dict(n=len(rows), complete=len(good), grasp=sum(r['grasp_s'] is not None for r in rows),
                lift=sum(r['first_20cm_s'] is not None for r in rows), table=sum(r['table'] for r in rows),
                top=sum(r['top_touch'] for r in rows), median_close_s=median('close_s'),
                median_grasp_s=median('grasp_s'), median_lift_s=median('first_20cm_s'),
                median_finish_s=median('stationary_finish_s', good),
                under2=sum(r['stationary_finish_s'] <= 2 for r in good))


def teacher(x):
    """Smooth warm-start demonstrations, never executed by the deployed actor."""
    xy, z = .03*x[..., :2], .02+.06*x[..., 2]
    velocity = x[..., 3:6]
    yaw, width, low = .3*x[..., 6], .04+.02*x[..., 7], .02+.025*x[..., 8]
    j6, goal = x[..., 9], .05*x[..., 10:12]-.27
    grip = torch.sigmoid((.0395-width)/.00045)
    clearance = 1-torch.exp(-((xy/.035).square().sum(-1)+(yaw/.58).square()))
    vertical = .013-z+.054*clearance*(1-grip)+.226*grip
    shift = grip*((z-.095)/.105).clamp(0, 1)
    lateral = xy-.05*goal*shift.unsqueeze(-1)
    unwind = ((j6-.47)*.65).clamp(0., .16)*((z-.045)/.085).clamp(0., 1.)
    turn = yaw*(1-grip*((z-.09)/.085).clamp(0, 1))+grip*unwind
    error = torch.cat((lateral, vertical.unsqueeze(-1)), -1)
    # Compress large errors smoothly. asinh has no finite output limit.
    delta = .0095*torch.asinh((error-.006*velocity)/.006)
    opening = .076-.043*torch.sigmoid((.029-low)/.0015)
    return torch.cat((delta, (.17*torch.tanh(2.5*turn)).unsqueeze(-1),
                      (20*opening-1).unsqueeze(-1)), -1)


class StressPlant(Plant):
    """Sensitivity probe, not another identified model."""
    delay_ticks = 5  # 5 ms at the 1 kHz physics rate

    def feedback(self):
        q, width = super().feedback()
        return np.deg2rad(np.round(np.rad2deg(q), 3)), round(width, 6)

    def reset(self, *, seed, options=None):
        self.substep = None
        nominal = self.start_joints
        rng = np.random.default_rng(seed+1000000)
        self.start_joints = nominal + rng.uniform(-.015, .015, 7)
        try:
            result = super().reset(seed=seed, options=options)
        finally:
            self.start_joints = nominal
        self.previous_target = self.q.copy()
        return result

    def _action_goal(self, action):
        self.substep = 0
        return super()._action_goal(action)

    def _arm_control(self, target):
        if self.substep is not None:
            # One 200 Hz scheduling period of command latency, independent
            # of the fit's near-zero delay. V112 position field is 16 bits.
            quantum = 25./65535
            target = np.floor((target+12.5)/quantum)*quantum-12.5
            if self.substep < self.delay_ticks:
                target = self.previous_target
            self.substep += 1
            self.previous_target = target
        super()._arm_control(target)


def initialize(gripper, parameters, plant=Plant, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE):
    global env, actors
    plant.gripper_config = gripper
    env = plant(control_hz=control_hz, scene_name=scene_name)
    env.apply_arm_fit(parameters)
    actors = {None: teacher}


def simulate(job):
    case, checkpoint, collect, trace = job
    if checkpoint not in actors:
        actors[checkpoint] = load(checkpoint)
    return rollout(env, actors[checkpoint], case, collect=collect, trace=trace)


def rollout(env, actor, case, *, collect=False, trace=None):
    """Drive a single MIT episode and optionally record the policy inputs and outputs."""
    controller = MitStudent(actor, env)
    options = {}
    if 'layout' in case:
        options.update(box_xy_yaw=case['layout'], bias_xy=case['bias_xy'])
    env.reset(seed=case['seed'], options=options)
    d = env.data
    anchor = None
    samples, frames = [], []
    gap = step = jaw_gap = speed = 0.
    blocked = None
    while not env.done:
        q, width = env.feedback()
        state = SimpleNamespace(q=q, qd=d.qvel[env.dofs], width=width)
        pose = env.seen.astype(float)
        pose[:2] += env.bias
        if anchor is None:
            anchor = pose.copy()
        try:
            action, desired, tips = controller.predict(state, pose)
            target = mit_waypoint(desired, env.target, state, env.period, fast_close=controller.fast_close)
            if not collect:
                controller.check(state, pose, target, tips, None, anchor)
            arm_error = float(max(abs(target[:7]-state.q)))
            width_error = float(abs(target[7]-state.width))
            if (width_error > jaw_gap_limit(target[7], state.width, fast_close=controller.fast_close)
                    or not 0 <= target[7] <= .100
                    or abs(target[7]-env.target[7]) > .16*env.period+1e-8):
                raise ValueError("Bridge limits")
        except ValueError as error:
            blocked = str(error)
            break
        speed = max(speed, float(max(abs(state.qd))))
        step = max(step, float(max(abs(target[:7]-env.target[:7]))))
        gap, jaw_gap = max(gap, arm_error), max(jaw_gap, width_error)
        if collect:
            samples.append(controller.features)
        if trace:
            frames.append(np.r_[d.qpos, state.qd, pose, action, target])
        controller.accept()
        env.target = target
        env.step(action)
    info = timings(env) if env.samples else dict(first_20cm_s=None, stationary_finish_s=None)
    row = dict(seed=case['seed'], layout=env.initial_box_xy_yaw, bias_xy=env.bias.tolist(),
               steps=env.steps, close_s=env.close_s, liftoff_s=env.first_liftoff_s,
               grasp_s=env.first_grasp_s, table=env.table_touch, top_touch=env.top_touch,
               peak_gap=gap, peak_step=step, peak_jaw_gap=jaw_gap, peak_speed=speed, blocked=blocked,
               first_20cm_s=info['first_20cm_s'], stationary_finish_s=info['stationary_finish_s'])
    if trace and frames:
        values = np.stack(frames)
        np.savez_compressed(trace, qpos=values[:, :env.model.nq], qd=values[:, -27:-20],
                            pose=values[:, -20:-13], action=values[:, -13:-8], target=values[:, -8:],
                            dt=env.period)
    return row, np.asarray(samples, dtype=np.float32).reshape(-1, FEATURES)


def batch(pool, cases, checkpoint, output, name, *, collect=False, trace=False):
    jobs = [(case, checkpoint, collect, output/f'{name}_{i:03d}.npz' if trace else None)
            for i, case in enumerate(cases)]
    rows, observations = zip(*pool.map(simulate, jobs))
    report = summary(rows)
    report.update(under3=sum(complete(r) and r['stationary_finish_s'] <= 3 for r in rows),
                  blocked=sum(bool(r['blocked']) for r in rows),
                  peak_gap=max(r['peak_gap'] for r in rows),
                  peak_step=max(r['peak_step'] for r in rows),
                  peak_jaw_gap=max(r['peak_jaw_gap'] for r in rows),
                  peak_speed=max(r['peak_speed'] for r in rows))
    print(name, report, flush=True)
    write_json(output/f'{name}.json', dict(summary=report, rows=rows))
    return report, np.concatenate(observations)


def cases(seed, n):
    return [dict(seed=i) for i in range(seed, seed+n)]


def audit_groups(scene_name, source):
    # Recorded layouts are absolute positions in the old workspace.
    unseen = ('unseen96', cases(214000, 96))
    if scene_name != DEFAULT_SCENE:
        return [unseen, ('fresh96', cases(215000, 96))]
    baseline = json.loads((source/'candidate_audit.json').read_text())
    return [('paired48', baseline[24:72]), ('recorded', baseline[72:]), unseen]


def physical_weights(actor, units):
    # Fold loss normalization into the final linear layer once on export.
    state = actor.state_dict()
    state['4.weight'] = state['4.weight']*units[:, None]
    state['4.bias'] = state['4.bias']*units
    return state


def train(pool, output, cfg):
    torch.manual_seed(cfg['seed'])
    actor = network()
    units = torch.tensor([.03, .03, .03, .1, 1.])
    examples, checkpoint, scores = [], None, []
    for i, (first, count) in enumerate(cfg['rollouts']):
        write_status(output, 'demonstrations' if i == 0 else 'dagger', sum(map(len, examples)))
        _, obs = batch(pool, cases(first, count), checkpoint, output, f'collect_{i}', collect=True)
        examples.append(obs)
        x = torch.from_numpy(np.concatenate(examples))
        y = teacher(x)/units
        write_status(output, 'fit', len(x), iteration=i)
        optimizer = torch.optim.Adam(actor.parameters(), lr=.003 if i == 0 else .001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['epochs'])
        for _ in range(cfg['epochs']):
            for ids in torch.randperm(len(x)).split(512):
                loss = (actor(x[ids])-y[ids]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            schedule.step()
        with torch.no_grad():
            rmse = (actor(x)-y).square().mean().sqrt().item()
        checkpoint = output/f'round_{i}.pt'
        torch.save(dict(profile=PROFILE, fit_sha256=FIT_SHA256, scene=digest(D435_CUBE),
                        urdf=digest(URDF), steps=len(x), actor=physical_weights(actor, units)), checkpoint)
        print('round', i, 'examples', len(x), 'train RMSE', rmse, flush=True)
        report, _ = batch(pool, cases(*cfg['validation']), checkpoint, output, f'validation_{i}')
        scores.append((report['complete'], -report['blocked'], -(report['median_finish_s'] or 99), i))
    selected = max(scores)[-1]
    final = output/'student.pt'
    final.write_bytes((output/f'round_{selected}.pt').read_bytes())
    write_status(output, 'trained', len(x), selected=selected, sha256=digest(final))
    print('selected', selected, digest(final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['train', 'audit', 'stress'])
    for argument in ('fit', 'source', 'output'):
        parser.add_argument('--'+argument, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    if digest(args.fit) != FIT_SHA256:
        raise ValueError("Wrong identification file")
    params = json.loads(args.fit.read_text())['parameters']
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    gripper = args.source/'student_right_gripper.json'
    hz, scene_name = DEFAULT_HZ, DEFAULT_SCENE
    if args.task != 'train':
        policy = load(args.output/'student.pt')
        hz, scene_name = policy.control_hz, policy.scene_name
    with ProcessPoolExecutor(args.workers, initializer=initialize, mp_context=mp.get_context('fork'),
                             initargs=(gripper, params, StressPlant if args.task == 'stress' else Plant,
                                       hz, scene_name)) as pool:
        if args.task == 'train':
            cfg = dict(seed=121443, epochs=60, rollouts=[[210000, 144], [211000, 96]],
                       validation=[212000, 32], fit_sha256=FIT_SHA256, gripper=digest(gripper),
                       mujoco=mujoco.__version__, torch=str(torch.__version__), profile=PROFILE)
            with record_run(args.output, cfg):
                train(pool, args.output, cfg)
        elif args.task == 'stress':
            batch(pool, cases(214000, 96), args.output/'student.pt', args.output, 'stress96', trace=args.trace)
        else:
            for name, jobs in [('development96', cases(213000, 96)), *audit_groups(scene_name, args.source)]:
                batch(pool, jobs, args.output/'student.pt', args.output, name, trace=args.trace)


if __name__ == '__main__':
    main()
