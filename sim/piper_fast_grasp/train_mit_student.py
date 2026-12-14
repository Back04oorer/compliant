"""Train from fresh MIT demonstrations, aggregate learner states and audit frozen models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .mit_student import (D435_CUBE, FIT_SHA256, MAX_STEPS, PROFILE, URDF, MitStudent,
                          digest, load, network)
from .open_first_eval import AuditEnv
from .run_record import record_run, write_json, write_status
from .student_trial import PERIOD, timed_waypoint
from .sysid_grasp_eval import complete, summary
from .timed_eval import timings


class Plant(AuditEnv):
    gravity_compensated = True
    episode_steps = MAX_STEPS

    def _action_goal(self, action):
        # The bounded message is the actual zero-order hold. No extrapolated q.
        self.reference.qpos[self.qa] = self.target[:7]
        return self.target[7]/2


def teacher(x):
    # Task-space feedback on observed position, measured tip motion and yaw.
    return torch.cat(((.03*x[..., :3]-.0065*x[..., 3:6])/.017,
                      1.8*x[..., 6:]), dim=-1).clamp(-1., 1.)


class StressPlant(Plant):
    """Sensitivity probe, not another identified model."""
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
            if self.substep < 5:
                target = self.previous_target
            self.substep += 1
            self.previous_target = target
        super()._arm_control(target)


def initialize(gripper, parameters, plant=Plant):
    global env, actors
    plant.gripper_config = gripper
    env = plant()
    env.apply_arm_fit(parameters)
    actors = {None: teacher}


def simulate(job):
    case, checkpoint, collect, trace = job
    if checkpoint not in actors:
        actors[checkpoint] = load(checkpoint)
    controller = MitStudent(actors[checkpoint], env)
    options = {}
    if 'layout' in case:
        options.update(box_xy_yaw=case['layout'], bias_xy=case['bias_xy'])
    env.reset(seed=case['seed'], options=options)
    d = env.data
    home, travel = env.q.copy(), 0.
    anchor = None
    samples, frames = [], []
    gap = jaw_gap = speed = 0.
    blocked = None
    while not env.done:
        state = SimpleNamespace(q=env.q, qd=d.qvel[env.dofs], width=float(np.clip(env.width, 0, .1)))
        if isinstance(env, StressPlant):
            state.q = np.deg2rad(np.round(np.rad2deg(state.q), 3))
            state.width = round(state.width, 6)
        pose = env.seen.astype(float)
        pose[:2] += env.bias
        if anchor is None:
            anchor = pose.copy()
        try:
            action, desired, _ = controller.predict(state, pose)
            travel = max(travel, max(abs(state.q-home)))
            target = timed_waypoint(desired, env.target, state, PERIOD, env.steps*PERIOD, travel)
            if not collect:
                controller.check_segment(state, pose, target, None, anchor)
            arm_error = float(max(abs(target[:7]-state.q)))
            width_error = float(abs(target[7]-state.width))
            if (arm_error > .060 or width_error > .008 or not 0 <= target[7] <= .100
                    or abs(target[7]-env.target[7]) > .00320001):
                raise ValueError("Bridge limits")
        except ValueError as error:
            blocked = str(error)
            break
        speed = max(speed, float(max(abs(state.qd))))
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
               steps=env.steps, open_s=env.open_s, close_s=env.close_s,
               close_height_m=env.close_height, ordered=bool(env.ordered),
               grasp_s=env.first_grasp_s, table=env.table_touch, top_touch=env.top_touch,
               peak_gap=gap, peak_jaw_gap=jaw_gap, peak_speed=speed, blocked=blocked,
               first_20cm_s=info['first_20cm_s'], stationary_finish_s=info['stationary_finish_s'])
    if trace and frames:
        values = np.stack(frames)
        np.savez_compressed(trace, qpos=values[:, :env.model.nq], qd=values[:, -27:-20],
                            pose=values[:, -20:-13], action=values[:, -13:-8], target=values[:, -8:],
                            dt=PERIOD)
    return row, np.asarray(samples, dtype=np.float32).reshape(-1, 7)


def batch(pool, cases, checkpoint, output, name, *, collect=False, trace=False):
    jobs = [(case, checkpoint, collect, output/f'{name}_{i:03d}.npz' if trace else None)
            for i, case in enumerate(cases)]
    rows, observations = zip(*pool.map(simulate, jobs))
    report = summary(rows)
    report.update(under3=sum(complete(r) and r['stationary_finish_s'] <= 3 for r in rows),
                  blocked=sum(bool(r['blocked']) for r in rows),
                  peak_gap=max(r['peak_gap'] for r in rows),
                  peak_jaw_gap=max(r['peak_jaw_gap'] for r in rows),
                  peak_speed=max(r['peak_speed'] for r in rows))
    print(name, report, flush=True)
    write_json(output/f'{name}.json', dict(summary=report, rows=rows))
    return report, np.concatenate(observations)


def cases(seed, n):
    return [dict(seed=i) for i in range(seed, seed+n)]


def train(pool, output, cfg):
    torch.manual_seed(cfg['seed'])
    actor = network()
    examples, checkpoint, scores = [], None, []
    for i, (first, count) in enumerate(cfg['rollouts']):
        write_status(output, 'demonstrations' if i == 0 else 'dagger', sum(map(len, examples)))
        _, obs = batch(pool, cases(first, count), checkpoint, output, f'collect_{i}', collect=True)
        examples.append(obs)
        x = torch.from_numpy(np.concatenate(examples))
        y = teacher(x)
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
                        urdf=digest(URDF), steps=len(x), actor=actor.state_dict()), checkpoint)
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
    with ProcessPoolExecutor(args.workers, initializer=initialize, mp_context=mp.get_context('fork'),
                             initargs=(gripper, params, StressPlant if args.task == 'stress' else Plant)) as pool:
        if args.task == 'train':
            cfg = dict(seed=121443, epochs=60, rollouts=[[210000, 144], [211000, 96]],
                       validation=[212000, 32], fit_sha256=FIT_SHA256, gripper=digest(gripper),
                       mujoco=mujoco.__version__, torch=str(torch.__version__), profile=PROFILE)
            with record_run(args.output, cfg):
                train(pool, args.output, cfg)
        elif args.task == 'stress':
            batch(pool, cases(214000, 96), args.output/'student.pt', args.output, 'stress96', trace=args.trace)
        else:
            baseline = json.loads((args.source/'candidate_audit.json').read_text())
            for name, jobs in [('paired48', baseline[24:72]), ('recorded', baseline[72:]),
                               ('development96', cases(213000, 96)), ('unseen96', cases(214000, 96))]:
                batch(pool, jobs, args.output/'student.pt', args.output, name, trace=args.trace)


if __name__ == '__main__':
    main()
