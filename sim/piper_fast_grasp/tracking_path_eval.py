"""Test TCP trackers against entire held-out Lift20 paths in free space."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .run_record import write_json
from .track_ppo import Policy, TrackerEnv


@torch.no_grad()
def compare(paths, checkpoints, output):
    with np.load(paths) as data:
        lengths = data['lengths']
        parts = np.split(data['pose'], lengths.cumsum()[:-1])
    padded = np.stack([np.pad(part, ((0, max(lengths)-len(part)), (0, 0)), mode='edge') for part in parts])
    wp.set_device('cuda:0')
    stream = wp.Stream('cuda:0')
    wp.set_stream(stream)
    torch.cuda.set_stream(wp.stream_to_torch(stream))
    target = torch.tensor(padded, device='cuda')
    lengths_gpu = torch.tensor(lengths, device='cuda')
    metrics = {}
    for key, path in checkpoints.items():
        checkpoint = torch.load(path, map_location='cuda')
        features = bool(checkpoint['config'].get('forward_prior'))
        env = TrackerEnv(len(parts), reference_features=features)
        policy = Policy(features).cuda()
        policy.load_state_dict(checkpoint['policy'])
        env.generator.manual_seed(117)
        env.reset()
        # The source trajectories all begin at the settled HOME pose.
        env.q.copy_(env.home)
        env.reference.copy_(env.q)
        wp.capture_launch(env.forward)
        errors = []
        for tick in range(1, padded.shape[1]):
            env.target = target[:, tick, :3]
            env.target_yaw = target[:, tick, 3] + torch.pi
            delta = target[:, tick] - target[:, tick-1]
            delta[:, 3] = torch.atan2(delta[:, 3].sin(), delta[:, 3].cos())
            env.command = delta.clamp(-delta.new_tensor([.008, .008, .008, .035]),
                                       delta.new_tensor([.008, .008, .008, .035]))
            _, measured = env.step(policy.actor(env.observe()))
            errors.append(measured[tick < lengths_gpu])
        error = torch.cat(errors)
        metrics[key] = dict(checkpoint=str(path), pos_mm=error[:, 0].mean().item(),
                            p95_mm=error[:, 0].quantile(.95).item(),
                            yaw_deg=error[:, 1].mean().item(), tilt_deg=error[:, 2].mean().item())
    result = dict(paths=len(parts), ticks=int(sum(lengths-1)), **metrics)
    # Summarize only runs evaluated on exactly the same object layouts.
    directory = output.parent
    cases = [json.loads(path.read_text()) for path in (paths.with_suffix('.json'),
             paths.parent/'local_100.json', directory/'expanded_100.json')]
    layouts = [[r['layout'] for r in entry['cases']] for entry in cases]
    if layouts[0] != layouts[1] or layouts[0] != layouts[2] or len(layouts[0]) != len(parts):
        raise ValueError('Mismatched Lift20 layouts')
    result.update(ik_success=cases[0]['success'], local_success=cases[1]['success'],
                  expanded_success=cases[2]['success'])
    cfg = json.loads((directory/'config.json').read_text())
    probe_path = Path(cfg['domain_probe'])
    with np.load(probe_path.with_suffix('.npz')) as bank:
        seeds = bank['pose']
    probe = json.loads(probe_path.read_text())
    covered = 0
    for batch in np.array_split(np.concatenate(parts), len(parts)):
        delta = batch[:, None] - seeds[None, :]
        angle = np.arctan2(np.sin(delta[..., 3]), np.cos(delta[..., 3]))
        close = (np.linalg.norm(delta[..., :3], axis=2) <= .015) & (np.abs(angle) <= .10)
        covered += int(close.any(axis=1).sum())
    result.update(successful_tcp_bounds=probe['successful_tcp_xyz_yaw_from_home'],
                  reset_proximity=dict(points=int(sum(lengths)), within_15mm_010rad=covered))
    boundary = directory/'expanded_probe.json'
    if boundary.is_file():
        expanded = json.loads(boundary.read_text())
        if [r['layout'] for r in expanded['cases']] != [r['layout'] for r in probe['cases']]:
            raise ValueError('Mismatched boundary layouts')
        result['calibration_grid'] = dict(layouts=expanded['layouts'], ik=probe['success'],
                                          expanded=expanded['success'])
    write_json(output, result)
    evaluation = json.loads((directory/'tracking_eval.json').read_text())
    evaluation['lift20_transfer'] = result
    write_json(directory/'tracking_eval.json', evaluation)
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('paths', 'local', 'expanded', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    compare(a.paths, dict(local=a.local, expanded=a.expanded), a.output)
