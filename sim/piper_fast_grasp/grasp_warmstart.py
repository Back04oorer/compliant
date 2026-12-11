"""Initialize a Lift20 actor on a new scene from simulated geometric grasps before PPO."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import torch

from .demo import geometry_actions
from .env import VerticalLift20Env
from .gpu_policy import load_actor
from .model import SCENES
from .pose_student import fit
from .run_record import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--timing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--seed', type=int, default=82000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(args.seed)
    policy = load_actor(args.resume)
    timing = json.loads(args.timing.read_text())
    samples = []
    successes = 0
    with closing(VerticalLift20Env(scene=SCENES[args.scene])) as env:
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            trajectory = []
            for action in geometry_actions(env, False, **timing):
                trajectory.append((obs, action.astype('float32')))
                obs, _, done, truncated, info = env.step(action)
                if done or truncated:
                    break
            if info['success']:
                successes += 1
                samples.extend(trajectory)
    if not samples:
        raise RuntimeError('No successful demonstrations in this scene')
    optimizer = torch.optim.Adam([*policy.mlp_extractor.policy_net.parameters(),
                                  *policy.action_net.parameters()], lr=0.0005)
    for _ in range(12):
        fit(policy, optimizer, samples, rng)
    torch.save(dict(policy=policy.state_dict(), steps=policy.num_timesteps), args.output/'policy.pt')
    write_json(args.output/'warmstart.json', dict(scene=args.scene, parent=str(args.resume.resolve()),
               timing=timing, seed=args.seed, episodes=args.episodes, successes=successes,
               labels=len(samples), epochs=72))


if __name__ == '__main__':
    main()
