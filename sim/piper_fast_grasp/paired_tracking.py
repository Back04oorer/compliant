"""Replay matched Lift20 task-space references through the IK and learned controllers."""
import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .gpu_env import damped_joint_increment
from .run_record import write_json
from .track_ppo import ARM_STEP, Policy, TrackerEnv


def round_trip(path):
    path = path.astype(float)
    path[:, 3] = np.unwrap(path[:, 3]) + np.pi
    ticks = np.arange(len(path))
    times = np.linspace(0, ticks[-1], 141)
    outbound = np.column_stack([np.interp(times, ticks, col) for col in path.T])
    return np.vstack((outbound, np.repeat(outbound[-1:], 10, axis=0), outbound[-2::-1],
                      np.repeat(outbound[:1], 10, axis=0)))


@torch.inference_mode()
def compare(source, checkpoint, output):
    seed = 20261210
    with np.load(source) as data:
        paths = np.split(data['pose'], data['lengths'].cumsum()[:-1])
    ids = np.sort(np.random.default_rng(seed).choice(len(paths), 30, replace=False))
    target = np.stack([round_trip(paths[i]) for i in ids])
    wp.set_device('cuda:0')
    stream = wp.Stream('cuda:0')
    wp.set_stream(stream)
    torch.cuda.set_stream(wp.stream_to_torch(stream))
    goals = torch.tensor(target, device='cuda', dtype=torch.float32)
    delta = goals[:, 1:] - goals[:, :-1]
    assert (delta.abs() <= delta.new_tensor([.008, .008, .008, .035])).all()
    model = Policy(reference_features=True).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cuda')['policy'])
    damping = .001 * torch.eye(6, device='cuda')
    traces = {}
    first_q = None
    for method in ('ik', 'rl'):
        env = TrackerEnv(len(ids), reference_features=True)
        env.generator.manual_seed(117)
        env.reset()
        env.q.copy_(env.home)
        env.reference.copy_(env.q)
        wp.capture_launch(env.forward)
        state = torch.cat((env.q, env.v, env.reference), dim=1)
        if first_q is None:
            first_q = state.clone()
        else:
            assert torch.equal(state, first_q)
        assert torch.allclose(env.tcp, goals[:, 0, :3], atol=1e-5)
        poses, tips, errors = [], [], []
        for i in range(delta.shape[1]):
            env.target = goals[:, i+1, :3]
            env.target_yaw = goals[:, i+1, 3]
            env.command = delta[:, i]
            obs = env.observe()
            if method == 'ik':
                command = damped_joint_increment(env.feature_ref, obs[:, -6:], damping) / ARM_STEP
            else:
                command = model.actor(obs)
            _, error = env.step(command)
            poses.append(env.q.clone())
            tips.append(env.tcp.clone())
            errors.append(error)
        for key, frames in [('qpos', poses), ('tcp', tips), ('error', errors)]:
            traces[method+'_'+key] = torch.stack(frames, dim=1).cpu().numpy()
    for values in traces.values():
        assert np.isfinite(values).all()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'paired_traces.npz', source_ids=ids+1, target=target[:, 1:], **traces)
    cases = []
    for i, source_id in enumerate(ids):
        case = dict(number=i+1, source_id=int(source_id)+1)
        for method in ('ik', 'rl'):
            e = traces[method+'_error'][i]
            case[method] = dict(mean_mm=float(e[:, 0].mean()), p95_mm=float(np.percentile(e[:, 0], 95)),
                                return_mm=float(e[-1, 0]), yaw_deg=float(e[:, 1].mean()),
                                series_mm=e[:, 0].round(3).tolist())
        cases.append(case)
    write_json(output/'metrics.json', dict(seed=seed, cases=cases, hz=50, ticks=300,
                                           source=str(source), checkpoint=str(checkpoint)))
    for method in ('ik', 'rl'):
        print(method, np.mean([case[method]['mean_mm'] for case in cases]), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'checkpoint', 'output'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    compare(args.source, args.checkpoint, args.output)
