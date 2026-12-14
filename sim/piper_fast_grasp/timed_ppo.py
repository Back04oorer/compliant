"""Train and evaluate a two-second Student entirely in MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .deadline_env import DeadlineCubeEnv, SpatialCubeEnv, SteadyCubeEnv
from .gpu_policy import load_actor
from .measured_ppo import evaluate
from .run_record import write_json


class Demonstration:
    """Simulation-only labels for the actor warm start; evaluation uses only the actor."""
    def __init__(self, env, stabilize_yaw=False):
        self.stabilize_yaw = stabilize_yaw
        self.env = env
        self.center = env.data.body(env.box_body).xpos[:2].copy()
        self.previous_tip = env.data.site_xpos[env.tip].copy()
        self.closing = self.lifting = False

    def action(self):
        env = self.env
        data = env.data
        box = data.body(env.box_body).xpos
        tip = data.site_xpos[env.tip]
        if tip[2]-box[2] < .045 and np.linalg.norm(tip[:2]-box[:2]) < .015:
            self.closing = True
        self.lifting |= self.closing and env.grip_duration >= .008
        target = np.r_[self.center, env.start_z+.23] if self.lifting else box + [0., 0., .010]
        if self.lifting and isinstance(env, SteadyCubeEnv):
            target[:2] = env.layout_center if isinstance(env, SpatialCubeEnv) else tip[:2]
        motion = (target-tip-1.2*(tip-self.previous_tip))/.024
        self.previous_tip = tip.copy()
        wrist_axis = -data.site_xmat[env.tip].reshape(3, 3)[:, 0]
        cube_axis = data.xmat[env.box_body].reshape(3, 3)[:, 0]
        yaw = np.arctan2(cube_axis[1], cube_axis[0])-np.arctan2(wrist_axis[1], wrist_axis[0])
        yaw = (yaw+np.pi/4) % (np.pi/2)-np.pi/4
        yaw_action = 3*yaw
        if self.lifting:
            yaw_action = -2*np.arctan2(wrist_axis[1],wrist_axis[0]) if self.stabilize_yaw else 0.
        opening = .034 if self.closing else .065
        return np.clip(np.r_[motion, yaw_action, opening/.05-1], -1., 1.).astype('f')


def init_worker(env_type):
    global env
    env = env_type()


def metrics(env, policy, seed, layout=None, trace=None):
    row = evaluate(env, policy, seed, layout, trace)
    row.update(first_20cm_s=env.first_height_s, elapsed_s=round(env.data.time-env.start_time, 6),
               table_contact=env.table_touch)
    row['clean_success'] = row['success'] and not env.table_touch
    return row


def collect(job):
    seed, checkpoint, teacher_fraction, stabilize_yaw = job
    actor = load_actor(checkpoint).eval()
    obs, _ = env.reset(seed=seed)
    teacher = Demonstration(env, stabilize_yaw)
    rng = np.random.default_rng(seed)
    samples = []
    while not env.done:
        label = teacher.action()
        samples.append((obs.copy(), label))
        action = label if rng.random() < teacher_fraction else actor.predict(obs)[0]
        obs, *_ = env.step(action)
    return samples


def validate(job):
    seed, path = job
    return metrics(env, load_actor(path).eval(), seed)


def score(rows):
    clean = [r for r in rows if not r['table_contact']]
    return (sum(r['clean_success'] for r in rows), sum(r['max_hold_s'] for r in clean),
            sum(r['secure_peak_m'] for r in clean), sum(r['grasp_s'] is not None for r in clean),
            -sum(r['elapsed_s'] for r in clean if r['clean_success']))


def imitate(actor, examples, seed, epochs):
    # Fold observation normalization into the actor so deployment retains the same 25 raw inputs.
    x, y = [torch.from_numpy(np.stack(col)) for col in zip(*examples)]
    mean, std = x.mean(0), x.std(0).clamp_min(.008)
    first = actor.mlp_extractor.policy_net[0]
    with torch.no_grad():
        first.bias.add_(first.weight @ mean)
        first.weight.mul_(std)
    x = (x-mean)/std
    optimizer = torch.optim.Adam([*actor.mlp_extractor.policy_net.parameters(), *actor.action_net.parameters()],
                                 lr=.0008)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=generator).split(256):
            delta = actor.action_net(actor.mlp_extractor.policy_net(x[ids]))-y[ids]
            loss = delta.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        first.weight.div_(std)
        first.bias.sub_(first.weight @ mean)


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--yaw-labels', action='store_true', help='Include wrist-yaw stabilization in the offline demonstration labels')
    parser.add_argument('--spatial', action='store_true', help='Use task-frame observations and train the steady lift at the workspace center')
    parser.add_argument('--steady', action='store_true', help='Use the 16-iteration contact comparison and reward world-frame stillness')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.rounds) < 1:
        parser.error('workers and rounds must be positive')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    actor = load_actor(args.parent)
    validation = list(range(83300,83310))
    first_test = 98000 if args.yaw_labels else 97000 if args.spatial else 96000 if args.steady else 95000
    heldout = list(range(first_test,first_test+32))
    layout = json.loads(args.layout.read_text())['xy_yaw']
    env_type = SpatialCubeEnv if args.spatial else SteadyCubeEnv if args.steady else DeadlineCubeEnv
    test_env = env_type()
    write_json(out/'config.json', dict(parent=str(args.parent), recorded_layout=str(args.layout),
               validation=validation, heldout=heldout, scene='d435-right-cube', pose_hz=30, policy_hz=50,
               simulated_pose=True, lift_m=.20, hold_s=1., deadline_s=2., comparator='<',
               spatial_observation=args.spatial, yaw_labels=args.yaw_labels, noslip_iterations=test_env.model.opt.noslip_iterations, reward=test_env.reward_name,
               cartesian_scale=test_env.cartesian_scale, servo_lead=test_env.servo_lead,
               joint_speed_rad_s=test_env.joint_speed, workers=args.workers, ppo_rounds=args.rounds))
    write_json(out/'baseline.json', metrics(test_env, actor, 123000, layout))
    def save(name, policy, steps):
        dest = out/(name+'.pt')
        torch.save(dict(policy=policy.state_dict(), steps=steps, simulation_profile=env_type.__name__),dest)
        return dest

    warm = args.parent
    best_rank = None
    best_path = None
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'), initializer=init_worker, initargs=(env_type,)) as pool:
        def select(path):
            nonlocal best_path, best_rank
            rows = list(pool.map(validate, [(s,path) for s in validation]))
            rank = score(rows)
            write_json(out/(path.stem+'_validation.json'), rows)
            print(path.stem, rank, flush=True)
            if best_rank is None or rank > best_rank:
                best_rank, best_path = rank, path
        examples = []
        for i, fraction in enumerate([1., .65, .25, .05]):
            jobs = [(82000+80*i+j, warm, fraction, args.yaw_labels) for j in range(80)]
            for sample in pool.map(collect, jobs):
                examples.extend(sample)
            imitate(actor, examples, 83+i, 64 if i == 0 else 22)
            warm = save('warm_'+str(i+1), actor, actor.num_timesteps)
            select(warm)
        start_path = best_path
        best_path = best_rank = None
        parent = load_actor(start_path)
        vec = SubprocVecEnv([env_type]*args.workers,start_method='fork')
        try:
            model = PPO('MlpPolicy', vec, device='cpu', seed=37, learning_rate=1e-5,
                        n_steps=128, batch_size=128, n_epochs=3, gamma=.99, use_sde=True, sde_sample_freq=4)
            model.policy.load_state_dict(parent.state_dict())
            with torch.no_grad():
                model.policy.log_std.fill_(-3.8)
            for i in range(args.rounds):
                model.learn(total_timesteps=128*args.workers,reset_num_timesteps=False)
                path = save('ppo_'+str(i+1), model.policy, parent.num_timesteps+model.num_timesteps)
                select(path)
        finally:
            vec.close()
        (out/'student.pt').write_bytes(best_path.read_bytes())
        selected = load_actor(out/'student.pt').eval()
        write_json(out/'selection.json',dict(warm=start_path.name,selected=best_path.name))
        write_json(out/'measured.json', metrics(test_env,selected,123000,layout,out/'measured_trace.npz'))
        write_json(out/'heldout.json',list(pool.map(validate,[(s,best_path) for s in heldout])))
    test_env.close()


if __name__ == '__main__':
    main()
