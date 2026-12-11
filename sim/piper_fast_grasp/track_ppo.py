"""Parallel PPO for NERO TCP tracking from online commands."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco_warp as mjw
import numpy as np
import torch
from torch import nn
import warp as wp

from .env import ARM_KP, FastGraspEnv
from .gpu_env import drive, rotate
from .run_record import record_run, write_json, write_status
from .tracking_policy import ARM_STEP, OBS_DIM, Policy

HORIZON = 64


class TrackerEnv:
    """64-tick episodes, alternating moving and holding a world-frame TCP target."""
    def __init__(self, n, domain=None, reference_features=False):
        self.n = n
        self.reset_bank = None
        if domain is not None:
            with np.load(domain.with_suffix('.npz')) as bank:
                self.reset_bank = torch.tensor(bank['q'], device='cuda')
                self.pose_bank = torch.tensor(bank['pose'], device='cuda')
        host = FastGraspEnv()
        host.reset(seed=0)
        host.data.joint('box_free').qpos[:2] = [-.2, .28]
        self.tip = host.tip
        self.home = torch.as_tensor(host.data.qpos.copy(), device='cuda', dtype=torch.float32)
        self.limits = torch.as_tensor(host.limits, device='cuda', dtype=torch.float32)
        self.m = mjw.put_model(host.model)
        self.d = mjw.put_data(host.model, host.data, nworld=n, nconmax=32, njmax=192)
        self.feature_ref = None
        if reference_features:
            self.feature_ref = mjw.put_data(host.model, host.data, nworld=n, nconmax=4, njmax=32)
        host.close()
        self.q = wp.to_torch(self.d.qpos)
        self.v = wp.to_torch(self.d.qvel)
        self.reference = self.q.clone()
        self.ref_wp = wp.from_torch(self.reference)
        if self.feature_ref is not None:
            self.feature_ref.qpos = self.ref_wp
        self.kp = wp.array(ARM_KP, dtype=float)
        self.jaw = wp.full(n, .038, dtype=float)
        self.goal_jaw = wp.full(n, .038, dtype=float)
        self.stream = wp.get_stream()
        self.z_axis = torch.tensor([0., 0., 1.], device='cuda').expand(n, 3)
        with wp.ScopedStream(self.stream):
            self.substep()
            with wp.ScopedCapture() as sub:
                self.substep()
            self.sub = sub.graph
            with wp.ScopedCapture() as fwd:
                mjw.forward(self.m, self.d)
            self.forward = fwd.graph
            if self.feature_ref is not None:
                with wp.ScopedCapture() as kin:
                    mjw.kinematics(self.m, self.feature_ref)
                self.ref_kin = kin.graph
        self.generator = torch.Generator(device='cuda')
        self.generator.manual_seed(11)

    def substep(self):
        wp.launch(drive, self.n, inputs=[self.d.ctrl, self.d.qfrc_bias, self.ref_wp, self.kp,
                                        self.goal_jaw, self.jaw])
        mjw.step(self.m, self.d)

    def uniform(self, width):
        return 2 * torch.rand((self.n, width), generator=self.generator, device='cuda') - 1

    def reset(self):
        with wp.ScopedStream(self.stream):
            mjw.reset_data(self.m, self.d)
            self.q.copy_(self.home)
            if self.reset_bank is None:
                self.q[:, 7:14] += self.uniform(7) * .035
            else:
                index = torch.randint(len(self.reset_bank), (self.n,), device='cuda', generator=self.generator)
                starts = torch.where(self.uniform(1) < -.75, self.home[7:14], self.reset_bank[index])
                self.q[:, 7:14] = (starts + self.uniform(7)*.018).clamp(*self.limits)
            self.reference.copy_(self.q)
            wp.capture_launch(self.forward)
        self.origin = self.tcp.clone()
        self.base_yaw = self.yaw.clone()
        self.target = self.origin.clone()
        self.target_yaw = self.base_yaw.clone()
        self.tick = 0
        self.command = torch.zeros(self.n, 4, device='cuda')
        return self.advance_target()

    @property
    def tcp(self):
        return wp.to_torch(self.d.site_xpos)[:, self.tip]

    @property
    def orientation(self):
        return wp.to_torch(self.d.site_xquat)[:, self.tip]

    @property
    def yaw(self):
        w, x, y, z = self.orientation.unbind(dim=1)
        return torch.atan2(2 * (x * y + w * z), 1 - 2 * (y.square() + z.square()))

    def errors(self):
        pos = self.target - self.tcp
        angle = self.target_yaw - self.yaw
        yaw = torch.atan2(angle.sin(), angle.cos())
        axis = rotate(self.orientation, self.z_axis)
        tilt = torch.atan2(axis[:, :2].norm(dim=1), -axis[:, 2])
        return pos, yaw, tilt

    def lift20_command(self):
        # Mix measured workspace cells, the full box layout, vertical lifts, and local moves.
        # Only start poses and spatial occupancy come from calibration.
        if self.tick % 32 == 0:
            mode = self.uniform(1)
            index = torch.randint(len(self.pose_bank), (self.n,), generator=self.generator, device='cuda')
            cell = self.pose_bank[index]
            rand = self.uniform(4)
            table_xy = rand[:, :2] * self.target.new_tensor([.055, .10]) + self.target.new_tensor([.38, 0.])
            height = torch.where(rand[:, 2] < 0, .017 + .010*(rand[:, 2]+1), .22 + .08*rand[:, 2])
            task_point = torch.cat((table_xy, height[:, None]), dim=1)
            local = self.target + rand[:, :3]*.065
            self.endpoint = torch.where(mode < -.35, cell[:, :3], torch.where(mode < .55, task_point, local))
            self.endpoint[:, 2].clamp_(min=.006)
            self.heading = torch.where(mode[:, 0] < -.35, cell[:, 3] + torch.pi,
                                       self.target_yaw + rand[:, 3]*1.65)
        delta = (self.endpoint - self.target).clamp(-.008, .008)
        angle = self.heading - self.target_yaw
        turn = torch.atan2(angle.sin(), angle.cos()).clamp(-.035, .035)
        self.command = torch.cat((delta, turn[:, None]), dim=1)
        if self.tick % 32 >= 28:
            self.command.zero_()

    def advance_target(self):
        # Online waypoint; 16 ticks to reach it, then hold for 16 ticks.
        if self.reset_bank is not None:
            self.lift20_command()
        elif self.tick % 32 == 0:
            endpoint = self.origin + .03 * self.uniform(3)
            heading = self.base_yaw + .18 * self.uniform(1).flatten()
            self.command = torch.cat(((endpoint - self.target) / 16,
                                      ((heading - self.target_yaw) / 16)[:, None]), dim=1)
        elif self.tick % 32 == 16:
            self.command.zero_()
        self.target = self.target + self.command[:, :3]
        self.target_yaw = self.target_yaw + self.command[:, 3]
        return self.observe()

    def observe(self):
        pos, yaw, _ = self.errors()
        obs = torch.cat((self.q[:, 7:14] - self.home[7:14], self.v[:, 6:13] * .2,
                          (self.reference[:, 7:14] - self.q[:, 7:14]) * 10, pos / .03,
                          yaw.sin()[:, None], yaw.cos()[:, None], rotate(self.orientation, self.z_axis)[:, :2],
                          self.command[:, :3] / .008, self.command[:, 3:] / .035), dim=1)

        if self.feature_ref is None:
            return obs
        wp.capture_launch(self.ref_kin)
        ref_tip = wp.to_torch(self.feature_ref.site_xpos)[:, self.tip]
        quat = wp.to_torch(self.feature_ref.site_xquat)[:, self.tip]
        w, x, y, z = quat.unbind(dim=1)
        ref_yaw = torch.atan2(2*(x*y+w*z), 1-2*(y.square()+z.square()))
        dyaw = self.target_yaw-ref_yaw
        turn = torch.atan2(dyaw.sin(), dyaw.cos()).clamp(-.035, .035)
        tilt = torch.cross(rotate(quat, self.z_axis), -self.z_axis, dim=1)
        return torch.cat((obs, self.reference[:, 7:14], (self.target-ref_tip).clamp(-.008, .008),
                          .3*tilt[:, :2], turn[:, None]), dim=1)

    def step(self, action):
        delta = action.clamp(-1, 1) * ARM_STEP
        self.reference[:, 7:14].add_(delta).clamp_(*self.limits)
        with wp.ScopedStream(self.stream):
            for _ in range(20):
                wp.capture_launch(self.sub)
            wp.capture_launch(self.forward)
        pos, yaw, tilt = self.errors()
        distance = pos.norm(dim=1)
        reward = -torch.log1p((distance / .01).square()) - .35 * torch.log1p((yaw / .07).square())
        reward -= .35 * torch.log1p((tilt / .07).square()) + .02 * action.clamp(-1, 1).square().mean(dim=1)
        self.tick += 1
        return reward, torch.stack((1000 * distance, yaw.abs().rad2deg(), tilt.rad2deg()), dim=1)


@torch.no_grad()
def evaluate(env, policy, seed, trace=None):
    env.generator.manual_seed(seed)
    obs = env.reset()
    errors, frames, targets = [], [], []
    for t in range(HORIZON):
        action = policy.actor(obs) if policy else torch.zeros(env.n, 7, device='cuda')
        _, metrics = env.step(action)
        errors.append(metrics)
        if trace is not None:
            frames.append(env.q[0].cpu().numpy().copy())
            targets.append(env.target[0].cpu().numpy().copy())
        if t + 1 < HORIZON:
            obs = env.advance_target()
    values = torch.stack(errors)
    if trace is not None:
        np.savez(trace, qpos=frames, target=targets)
    return dict(episodes=env.n, seed=seed, pos_mm=values[..., 0].mean().item(),
                p95_mm=values[..., 0].quantile(.95).item(), yaw_deg=values[..., 1].mean().item(),
                tilt_deg=values[..., 2].mean().item())


def train(out, n, updates, seed, domain=None, prior=None, resume=None):
    wp.set_device('cuda:0')
    stream = wp.Stream('cuda:0')
    wp.set_stream(stream)
    torch.cuda.set_stream(wp.stream_to_torch(stream))
    torch.manual_seed(seed)
    cfg = dict(task='tcp_tracking', robot='nero_agx_gripper', observation='joint_tcp_error',
               physics='mujoco_warp', device='cuda:0', seed=seed, n_envs=n, n_steps=HORIZON,
               steps=n*HORIZON*updates, action_dim=7, observation_dim=OBS_DIM, control_hz=50,
               init_jitter_rad=.035, waypoint_half_width_m=.03, yaw_half_width_rad=.18,
               move_ticks=16, hold_ticks=16, reward='tcp_position_yaw_tilt_effort',
               learning_rate=.0004, gamma=.97, gae_lambda=.95, clip=.2, epochs=4,
               validation_seed=18001, test_seed=28001)
    source = None
    start = 0
    if resume is not None:
        if domain is not None or prior is not None:
            raise ValueError('A resumed run inherits its domain and prior from the checkpoint.')
        source = torch.load(resume, map_location='cpu')
        parent = source['config']
        domain = Path(parent['domain_probe']) if parent.get('domain_probe') else None
        prior = Path(parent['forward_prior']) if parent.get('forward_prior') else None
        start = source['steps']
        cfg.update(resume=str(resume.resolve()), initial_timesteps=start,
                   resumed_optimizer='optimizer' in source)
    if domain is not None:
        probe = json.loads(domain.read_text())
        cfg.pop('waypoint_half_width_m')
        cfg.pop('yaw_half_width_rad')
        cfg.update(domain='lift20_workspace', domain_probe=str(domain.resolve()), move_ticks=28, hold_ticks=4,
                   init_jitter_rad=.018, command_xyz_max_m=.008, command_yaw_max_rad=.035,
                   source_tcp_xyz_yaw_bounds=probe['tcp_xyz_yaw_from_home'],
                   source_joint_bounds=probe['joints'], occupied_reset_cells=probe['occupied_reset_cells'])
    if prior is not None:
        cfg.update(forward_prior=str(prior.resolve()), observation_dim=OBS_DIM+13,
                   reference_residual_limit=.025)
    out.mkdir(parents=True, exist_ok=True)
    with record_run(out, cfg, resume):
        write_json(out/'config.json', cfg)
        write_status(out, 'warmup', start)
        env, val = TrackerEnv(n, domain, prior is not None), TrackerEnv(64, domain, prior is not None)
        env.generator.manual_seed(seed)
        policy = Policy(reference_features=prior is not None).cuda()
        if source is not None:
            policy.load_state_dict(source['policy'])
        elif prior is not None:
            policy.actor.prior.load_state_dict(torch.load(prior, map_location='cuda'))
        optimizer = torch.optim.Adam(policy.parameters(), lr=cfg['learning_rate'])
        if source is not None and 'optimizer' in source:
            optimizer.load_state_dict(source['optimizer'])
        history = []
        def checkpoint(steps):
            tmp = out/'policy.tmp'
            torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), steps=steps, config=cfg), tmp)
            tmp.replace(out/'policy.pt')
        def validate(steps):
            history.append(dict(steps=steps, **evaluate(val, policy, cfg['validation_seed'])))
            write_json(out/'tracking_curve.json', history)
        validate(start)
        baseline = evaluate(val, None, cfg['test_seed'])
        started = perf_counter()
        for update in range(1, updates + 1):
            with torch.no_grad():
                obs = env.reset()
                states, actions, logps, values, rewards = [], [], [], [], []
                for t in range(HORIZON):
                    dist = policy.distribution(obs)
                    action = dist.sample()
                    states.append(obs)
                    actions.append(action)
                    logps.append(dist.log_prob(action).sum(-1))
                    values.append(policy.critic(obs).flatten())
                    reward, _ = env.step(action)
                    rewards.append(reward)
                    if t + 1 < HORIZON:
                        obs = env.advance_target()
                # Each rollout ends the fixed-duration task.
                following = torch.zeros_like(reward)
                gae = torch.zeros_like(reward)
                advantages = []
                for t in reversed(range(HORIZON)):
                    gae = rewards[t] + .97 * following - values[t] + .97 * .95 * gae
                    advantages.append(gae)
                    following = values[t]
                adv = torch.cat(advantages[::-1])
                returns = adv + torch.cat(values)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                x, a, old = map(torch.cat, (states, actions, logps))
            for _ in range(cfg['epochs']):
                for ix in torch.randperm(x.shape[0], device='cuda').split(2048):
                    dist = policy.distribution(x[ix])
                    ratio = (dist.log_prob(a[ix]).sum(-1) - old[ix]).exp()
                    actor = -torch.minimum(ratio*adv[ix], ratio.clamp(.8, 1.2)*adv[ix]).mean()
                    loss = actor + .5 * (policy.critic(x[ix]).flatten() - returns[ix]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), .5)
                    optimizer.step()
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite PPO loss')
            steps = start + update * n * HORIZON
            elapsed = perf_counter() - started
            if update == 1 or update % 8 == 0 or update == updates:
                validate(steps)
                checkpoint(steps)
                print(steps, history[-1], flush=True)
            write_status(out, 'training', steps, episodes=update*n, rate=(steps-start)/elapsed, elapsed_s=elapsed)
        write_status(out, 'final_eval', steps, episodes=update*n)
        final = evaluate(val, policy, cfg['test_seed'], out/'tracking_rollout.npz')
        write_json(out/'tracking_eval.json', dict(hold=baseline, policy=final))
        elapsed = perf_counter() - started
        write_json(out/'timing.json', dict(steps=steps-start, seconds=elapsed, steps_per_second=(steps-start)/elapsed))
        write_status(out, 'complete', steps, episodes=update*n, rate=(steps-start)/elapsed, elapsed_s=elapsed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--envs', type=int, default=256)
    parser.add_argument('--updates', type=int, default=80)
    parser.add_argument('--resume', type=Path, help='Continue training from a saved tracker')
    parser.add_argument('--forward-prior', type=Path, help='Initialize the joint-reference model')
    parser.add_argument('--domain-probe', type=Path, help='Lift20 workspace calibration JSON and pose bank')
    parser.add_argument('--seed', type=int, default=11)
    args = parser.parse_args()
    if min(args.envs, args.updates) < 1:
        parser.error('envs and updates must be positive')
    train(args.output, args.envs, args.updates, args.seed, args.domain_probe, args.forward_prior, args.resume)
