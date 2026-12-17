"""On-policy PPO for the identified 50 or 100 Hz MIT grasp task."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import math
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from torch import nn

from .mit_student import (CENTERED_SPAN, TOPCAM_TABLE_CENTER, DEFAULT_SCENE, MIT_SCENES, DEFAULT_HZ, FEATURES, FIT_SHA256, PROFILE,
                          TRIAL_SECONDS, URDF, MitStudent, TOPCAM_SCENE, WIDE_SPAN, digest, load, network, wide_workspace)
from .run_record import record_run, write_json, write_status
from .student_trial import mit_waypoint
from .train_mit_student import Plant, StressPlant, physical_weights

# Unit conversion for the Gaussian and its loss only. No tanh or Cartesian clip.
UNITS = (.030, .030, .045, .18, 1.)
NOISE = (.31, .31, .68, .42, .28)
GAMMA = .993
LAMBDA = .95


class Sampler(Plant):
    """Call the same MuJoCo library from C for the inner contact loop."""
    def __init__(self, path, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE):
        super().__init__(control_hz, scene_name)
        lib = ctypes.CDLL(str(path.resolve()))
        if not hasattr(lib, 'advance_ticks'):
            raise ValueError('Rebuild the sampling library from mit_ppo_step.c for variable control rates')
        if (lib.compiled_version() != mujoco.mj_version() or self.model.opt.timestep != .001
                or self.lift_target != .2):
            raise ValueError('Sampling library or task version mismatch')
        self.ticks = round(self.period/self.model.opt.timestep)
        self.library = lib
        self.advance = lib.advance_ticks
        self.advance.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_double]*2 + [ctypes.c_int]
        self.advance.restype = None
        self.ids = np.array([self.box, self.box_body, self.table, self.tip, *self.pads,
                             *self.pad_sites, *self.jaws], dtype=np.int32)

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.metrics = np.zeros(20)
        self.metrics[0] = self.jaw_target
        return result

    def _advance(self, args):
        self._arm_control(self.target[:7])
        self.advance(*args, self.ticks)

    def step(self, action):
        d, m, s = self.data, self.model, self.metrics
        self._advance((m._address, d._address, self.ids.ctypes.data, s.ctypes.data,
                       self.jaw_goal(), self.start_z))
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError('Unstable dynamics')
        self.steps += 1
        self.jaw_target, self.grip_duration = s[0], s[1]*.001
        if s[2] and self.first_grasp_s is None:
            self.first_grasp_s = self.steps*self.period
        self.top_touch, self.table_touch, self.best_lift = bool(s[3]), bool(s[4]), s[5]
        if s[6] and self.first_height_s is None:
            self.first_height_s = self.steps*self.period
        self.still_duration, self.best_hold_s = s[7]*.001, s[8]*.001
        if s[9]:
            self.finish_s = round((self.steps-1)*self.period+s[9]*.001, 6)
        self.best_distance = min(self.best_distance, self._alignment_error())
        p = d.xpos[self.box_body]
        lost = p[2] < self.surface-.04 or np.any(p[:2] <= self.xy_min) or np.any(p[:2] >= self.xy_max)
        self.done = self.finish_s is not None or lost or self.steps >= self.episode_steps
        return self._observe(), 0., self.done, False, dict(lost=lost, height_m=p[2]-self.start_z)


class StressSampler(Sampler, StressPlant):
    """Run the same perturbed plant with a delayed target switch inside each control period."""
    def __init__(self, path, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE):
        super().__init__(path, control_hz, scene_name)
        if not hasattr(self.library, 'advance_range'):
            raise ValueError('Rebuild mit_ppo_step.c for delayed sampling')
        self.segment = self.library.advance_range
        self.segment.argtypes = [*self.advance.argtypes, ctypes.c_int]
        self.segment.restype = None

    def _advance(self, args):
        # Keep the contact clock continuous across the switch. A mid-step
        # mj_forward would change the solver warm start relative to StressPlant.
        for start, end in ((0, self.delay_ticks), (self.delay_ticks, self.ticks)):
            self.substep = start
            self._arm_control(self.target[:7])
            self.segment(*args, start, end)
        mujoco.mj_forward(self.model, self.data)


def initialize(gripper, fit, library=None, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE,
               pad_reward=False, mix_stress=False, wide=False, centered=False):
    global env, stress_env
    Plant.gripper_config = gripper

    def make(plant, sampler):
        e = sampler(library, control_hz, scene_name) if library else plant(control_hz, scene_name)
        e.apply_arm_fit(fit)
        e.pad_reward = pad_reward
        e.wide = wide or centered
        if e.wide:
            wide_workspace(e, centered=centered)
            if plant is StressPlant:
                e.delayed_gripper()
        return e

    env = make(Plant, Sampler)
    stress_env = make(StressPlant, StressSampler) if mix_stress else None


def pad_score(offset, axes):
    """Prefer centering on the flat pad, leaving the cube below the wider finger base."""
    x, _, z = offset @ axes
    return math.exp(-.5*((x/.008)**2 + ((z-.014)/.004)**2))


def potential(e):
    """Dense scores for geometry, actual two-pad contacts, lift and stillness."""
    d = e.data
    tip = d.site_xpos[e.tip]
    box = d.xpos[e.box_body]
    offset = box-tip
    lateral = math.hypot(*offset[:2])
    vertical = abs(offset[2])
    # The square has four equivalent grasps. Score the nearest face normal.
    axis = d.site_xmat[e.tip].reshape(3, 3)[:, 1]
    local = d.xmat[e.box_body].reshape(3, 3).T @ axis
    mismatch = min(abs(local[0]), abs(local[1]))
    distance = math.hypot(lateral, vertical)
    reach = (-1.6*math.asinh(lateral/.018) - 1.3*math.asinh(vertical/.035)
             - .75*math.asinh(mismatch/.22))
    # Reward enclosing the actual box between the inner planes of the fingers.
    span = 2*(abs(offset @ axis) + abs(local) @ (e.box_half_extents-e.corner_radius)
              + e.corner_radius)
    opening = e.width
    enclosure = math.tanh((opening-span)/.012)
    near = math.exp(-distance/.020)
    reach += .45*enclosure*(1-near) + 2*near + math.exp(-e._alignment_error()/.012)
    grip = min(1., e.grip_duration/.035)
    lift = max(0., float(box[2]-e.start_z))
    progress = min(lift/.20, 1.)
    steady = min(e.still_duration, 1.)
    return (reach + grip*(1.5 + 5*math.asinh(min(lift, .20)/.012) + 12*progress)
            + 5*steady - 60*max(0., lift-.22))


def reward(before, after, elapsed, success, failed, time_scale=1.):
    # Progress plus a running cost. Finishing earlier earns a larger bonus.
    result = after-before - .012*time_scale
    if failed:
        return result-2.
    if success:
        result += 12. + 8.*max(0., 3.-elapsed) + 6.*(elapsed <= 2.)
    return result


def path_cost(tips, pose):
    """Smooth cost near a rejected segment. Does not change the IK or jaw target."""
    cost = 0.
    # Cost only. Validation checks the measured and predicted endpoints.
    for t in (0., .5, 1.):
        x, y, z = tips[0] + t*(tips[1]-tips[0]) - pose[:3]
        clearance = max(z-.035, .025-math.hypot(x, y))
        cost = max(cost, .5-.5*math.tanh(clearance/.006))
    return cost


class Gaussian:
    """Sample the raw action before mapping the jaw to the actuator protocol."""
    def __init__(self, weights, noise):
        self.weights, self.noise = weights, iter(noise)
        self.units = np.asarray(UNITS, dtype=np.float32)

    def __call__(self, x):
        w1, b1, w2, b2, w3, b3 = self.weights
        h = np.tanh(w1 @ x.numpy() + b1)
        self.mean = w3 @ np.tanh(w2 @ h + b2) + b3
        self.action = self.mean + next(self.noise)
        return torch.from_numpy(self.action*self.units)


def episode(job, stress=False):
    seed, weights, sigma, horizon, spread, weight, precision = job
    validation = not sigma.any()
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((horizon, 5), dtype=np.float32)*sigma
    actor = Gaussian(weights, noise)
    e = stress_env if stress else env
    e.reset(seed=seed, options={'layout_scale': spread})
    time_scale = DEFAULT_HZ*e.period
    actor.lift_feedback = getattr(e, "lift_feedback", None)
    ctrl = MitStudent(actor, e)
    data = []
    before = potential(e)
    best = before
    failed = blocked = False
    for i in range(horizon):
        q, width = e.feedback()
        state = SimpleNamespace(q=q, width=width)
        pose = e.seen.astype(float)
        pose[:2] += e.bias
        if not i:
            anchor = pose.copy()
        try:
            action, desired, tips = ctrl.predict(state, pose)
        except ValueError as error:
            if '空夹' not in str(error) and '雅可比' not in str(error) and '奇异' not in str(error):
                raise
            failed = True
            r = -2.
        else:
            e.target = mit_waypoint(desired, e.target, state, min(ctrl.period, e.period), fast_close=e.wide)
            if validation:
                state.qd = e.data.qvel[e.dofs]
                try:
                    ctrl.check(state, pose, e.target, tips, None, anchor)
                except ValueError:
                    failed = blocked = True
                    data.append((ctrl.features, actor.action, actor.mean, -2.))
                    break
            ctrl.accept()
            _, _, _, _, info = e.step(action)
            after = potential(e)
            failed = (e.top_touch or e.table_touch or info['lost']
                      or info['height_m'] > .245 or e.data.site_xpos[e.tip, 2] > .33
                      or np.linalg.norm(e.data.xpos[e.box_body, :2]-e.initial_box_xy_yaw[:2]) > .045)
            r = reward(before, after, e.finish_s or e.steps*e.period, e.finish_s is not None,
                       failed, time_scale)
            # Running costs integrate over seconds. Progress and terminal events are paid once.
            r -= time_scale*.004*float(actor.action[:4] @ actor.action[:4])
            if e.grip_duration > 0:
                r += time_scale*.12*min(1., max(0., info['height_m']/.2))
                if e.pad_reward:
                    # This shapes the return only. Success still requires the
                    # original inner-face contact and unsupported hold tests.
                    offset = e.data.xpos[e.box_body] - e.data.site_xpos[e.tip]
                    score = pad_score(offset, e.data.site_xmat[e.tip].reshape(3, 3))
                    r += time_scale*(.6*score-.3)
            if weight:
                drift = np.linalg.norm(e.data.xpos[e.box_body, :2]-e.initial_box_xy_yaw[:2])
                r -= time_scale*weight*(.85*path_cost(tips, pose) + .08*(drift/.025)**2)
                if e.grip_duration > 0 and info['height_m'] >= .2:
                    speed = np.linalg.norm(e.data.qvel[:3])
                    r += time_scale*weight*(.18 + .28*math.exp(-speed/.03))
            if precision:
                # Pay for an early stationary finish, not for staying in the air
                # to collect more running rewards. No reference actions.
                if e.finish_s is not None and not failed:
                    r += 16. + 30.*max(0., 2.88-e.finish_s)
                if failed:
                    r -= 8.
                if e.grip_duration > 0 and info['height_m'] >= .2:
                    r -= time_scale*.45
                r -= time_scale*.45*path_cost(tips, pose)
            before, best = after, max(best, after)
        data.append((ctrl.features, actor.action, actor.mean, r))
        if e.done or failed:
            break
    obs, actions, means, rewards = map(np.asarray, zip(*data))
    stats = [sum(rewards), best, e.best_distance*1000, e.first_grasp_s is not None,
             e.best_lift*1000, e.first_height_s is not None, e.finish_s is not None and not failed,
             failed, e.best_hold_s, len(data), blocked,
             e.finish_s is not None and e.finish_s <= 2. and not failed]
    return obs, actions, means, rewards, stats


def advantages(rewards, values, ends, gamma=GAMMA, gae_lambda=LAMBDA):
    """GAE for concatenated, complete finite-horizon episodes (including failures)."""
    result = np.empty_like(values)
    tail = following = 0.
    for i in reversed(range(len(rewards))):
        if ends[i]:
            following = tail = 0.
        tail = rewards[i]+gamma*following-values[i]+gamma*gae_lambda*tail
        result[i] = tail
        following = values[i]
    return result


def update(batch, actor, critic, sigma, optimizer, value_optimizer, epochs, gamma=GAMMA, gae_lambda=LAMBDA):
    obs, actions, means, rewards, stats = zip(*batch)
    x, a, mu, r = (np.concatenate(b).astype(np.float32) for b in (obs, actions, means, rewards))
    ends = np.zeros(len(r), dtype=bool)
    ends[np.cumsum(list(map(len, rewards)))-1] = True
    device = next(actor.parameters()).device
    x, a, mu, std = (torch.as_tensor(z, device=device) for z in (x, a, mu, sigma))
    with torch.no_grad():
        v = critic(x).squeeze(-1)
        adv = torch.as_tensor(advantages(r, v.cpu().numpy(), ends, gamma, gae_lambda), device=device)
        returns = adv + v
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        old = ((a-mu)/std).square().sum(-1)
    kl = 0.
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(384 if device.type == 'cpu' else 2048):
            if kl < .024:
                pred = actor(x[idx])
                ratio = ((old[idx]-((a[idx]-pred)/std).square().sum(-1))*.5).exp()
                obj = torch.minimum(ratio*adv[idx], ratio.clamp(.8, 1.2)*adv[idx])
                optimizer.zero_grad()
                (-obj.mean()).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            loss = (critic(x[idx]).squeeze(-1)-returns[idx]).square().mean()
            value_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 2., error_if_nonfinite=True)
            value_optimizer.step()
        with torch.no_grad():
            kl = float(.5*((actor(x)-mu)/std).square().sum(-1).mean())
    return len(x), kl, np.mean(stats, axis=0)


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def export(actor, steps, control_hz=DEFAULT_HZ, scene_name=DEFAULT_SCENE, wide=False, centered=False):
    span = CENTERED_SPAN if centered else WIDE_SPAN if wide else None
    return dict(profile=PROFILE, fit_sha256=FIT_SHA256, scene=digest(MIT_SCENES[scene_name]),
                scene_name=scene_name, urdf=digest(URDF), gravity_compensated=True,
                algorithm='PPO', steps=steps, control_hz=control_hz, workspace_m=span,
                workspace_center_m=TOPCAM_TABLE_CENTER if centered else None,
                actor=physical_weights(actor, torch.tensor(UNITS)))


def ppo_actor(path, scene_name=None):
    """Reopen only an exported PPO from this dynamics profile in Gaussian units."""
    if torch.load(path, map_location='cpu', weights_only=True).get('algorithm') != 'PPO':
        raise ValueError('Expected an MIT PPO checkpoint')
    actor = load(path).train()
    if scene_name is not None and scene_name != actor.scene_name:
        raise ValueError('PPO checkpoint belongs to another scene')
    with torch.no_grad():
        actor[-1].weight.div_(torch.tensor(UNITS)[:, None])
        actor[-1].bias.div_(torch.tensor(UNITS))
    return actor


def train(pool, cfg, out):
    torch.manual_seed(cfg['seed'])
    centered = cfg.get('centered', False)
    wide = cfg.get('wide', False) or centered
    precision = cfg['refine_ppo'] is not None
    if precision:
        actor = ppo_actor(cfg['refine_ppo'], cfg['scene'])
        if actor.wide and not wide:
            raise ValueError('Refining an expanded checkpoint requires --wide or --centered')
        if wide and not actor.wide:
            # Transfer the old prior on absolute box XY without saturating tanh.
            with torch.no_grad():
                span = torch.tensor(CENTERED_SPAN) if centered else WIDE_SPAN
                actor[0].weight[:, -2:] *= torch.tensor([.05, .09])/span
    else:
        actor = network()
        nn.init.orthogonal_(actor[-1].weight, gain=.02)
        nn.init.zeros_(actor[-1].bias)
    critic = nn.Sequential(nn.Linear(FEATURES, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(),
                           nn.Linear(96, 1))
    opt = torch.optim.Adam(actor.parameters(), lr=cfg['lr'], eps=1e-5)
    vopt = torch.optim.Adam(critic.parameters(), lr=.002)
    steps = iteration = 0
    best = None
    save(out/'initial.pt', export(actor, 0, cfg['control_hz'], cfg['scene'], wide, centered))
    start = monotonic()
    while steps < cfg['steps']:
        fraction = steps/cfg['steps']
        std = max(.065, 1.-fraction*1.1)
        spread = min(1., .40+fraction*4.)
        weights = [p.detach().numpy() for p in actor.parameters()]
        weight = min(1., max(0., (fraction-.10)/.2))
        if precision:
            start_std = cfg['refine_std']
            std, spread, weight = start_std-(start_std-.03)*fraction, 1., 1.
            if wide and not actor.wide:
                spread = min(1., .32 + 1.5*fraction)
        sigma = (np.asarray(NOISE)*std).astype(np.float32)
        opt.param_groups[0]['lr'] = cfg['lr']*std
        jobs = [(cfg['seed']*100000 + iteration*cfg['episodes']+i, weights, sigma,
                 cfg['horizon'], spread, weight, precision) for i in range(cfg['episodes'])]
        perturbed = [cfg['mix_stress'] and bool((iteration+i) % 2) for i in range(len(jobs))]
        batch = list(pool.map(episode, jobs, perturbed))
        count, kl, stats = update(batch, actor, critic, sigma, opt, vopt, cfg['epochs'],
                                  cfg['gamma'], cfg['gae_lambda'])
        steps += count
        iteration += 1
        names = ('reward', 'score', 'distance_mm', 'grasp', 'lift_mm', 'height', 'success',
                 'failed', 'hold', 'length', 'blocked', 'under2')
        row = dict(iteration=iteration, steps=steps, fps=round(steps/(monotonic()-start)),
                   kl=round(kl, 5), noise=round(std, 3), spread=round(spread, 3),
                   **dict(zip(names, np.round(stats, 4).tolist())))
        print(json.dumps(row), flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        write_status(out, 'training', **row)
        if iteration == 1 or iteration % cfg['eval_every'] == 0 or steps >= cfg['steps']:
            weights = [p.detach().numpy() for p in actor.parameters()]
            jobs = [(212000+i, weights, np.zeros(5, np.float32), cfg['horizon'], 1., 1., precision)
                    for i in range(cfg['validation'])]
            records = np.asarray([result[-1] for result in pool.map(episode, jobs)])
            score = records.mean(axis=0)
            paired = {}
            if cfg['mix_stress']:
                stressed = np.asarray([r[-1] for r in pool.map(episode, jobs, [True]*len(jobs))])
                paired = dict(nominal_success=float(score[6]), stress_success=float(stressed[:, 6].mean()))
                # Sum paired counts before division so equal success totals
                # use the speed tie-breaker even for non-binary fractions.
                score = (records+stressed).mean(axis=0)/2
            selection = (score[6], score[11], score[5], score[4], score[3], score[0])
            val = dict(steps=steps, **dict(zip(names, np.round(score, 4).tolist())), **paired)
            print('validation', json.dumps(val), flush=True)
            with (out/'validation.jsonl').open('a') as f:
                f.write(json.dumps(val)+'\n')
            if best is None or selection > best:
                best = selection
                save(out/'student.pt', export(actor, steps, cfg['control_hz'], cfg['scene'], wide, centered))
                write_json(out/'selection.json', val)
            save(out/'latest.pt', dict(actor=actor.state_dict(), critic=critic.state_dict(),
                                       optimizer=opt.state_dict(), value_optimizer=vopt.state_dict(),
                                       steps=steps, iteration=iteration, control_hz=cfg['control_hz'],
                                       scene_name=cfg['scene'], scene=cfg['scene_sha256'], rng=torch.get_rng_state()))
    write_status(out, 'trained', steps, iteration=iteration, sha256=digest(out/'student.pt'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--refine-ppo', type=Path, help='Optional second phase from this run’s PPO export')
    parser.add_argument('--refine-std', type=float, default=.13,
                        help='Initial exploration scale during refinement, annealed to 0.03')
    parser.add_argument('--pad-reward', action='store_true', help='Shape the grasp offset on the 40 mm cube')
    area = parser.add_mutually_exclusive_group()
    area.add_argument('--wide', action='store_true', help='TopCam 30 cm square, fast closing and delayed stress jaw')
    area.add_argument('--centered', action='store_true', help='TopCam 20 x 30 cm centered on the table projection')
    parser.add_argument('--mix-stress', action='store_true',
                        help='Alternate nominal and perturbed episodes and validate both on the same layouts')
    parser.add_argument('--fit', type=Path, default=Path('outputs/mit_sysid/next_20261214_121443/fit.json'))
    parser.add_argument('--gripper', type=Path, default=Path('outputs/mit_sysid/grasp_open_first_121443/legion/student_right_gripper.json'))
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--episodes', type=int, default=24)
    parser.add_argument('--control-hz', type=int, choices=(50, 100), default=DEFAULT_HZ)
    parser.add_argument('--scene', choices=MIT_SCENES, default=DEFAULT_SCENE)
    parser.add_argument('--horizon', type=int, help='Steps per episode, defaults to 2.88 seconds')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=.00055)
    parser.add_argument('--seed', type=int, default=121445)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--validation', type=int, default=12)
    parser.add_argument('--steps', type=int, default=2400000)
    args = parser.parse_args()
    if (args.wide or args.centered) and (args.scene != TOPCAM_SCENE or args.control_hz != 100):
        parser.error('--wide and --centered require the TopCam scene and 100 Hz')
    if args.horizon is None:
        args.horizon = round(2.88*args.control_hz)
    if not .03 <= args.refine_std <= 1.:
        parser.error('Refinement noise scale must be in [0.03, 1]')
    if min(args.workers, args.steps, args.epochs, args.eval_every, args.validation) < 1:
        parser.error('Training and validation counts must be positive')
    if args.seed < 0 or not 0 < args.lr < 1 or args.episodes < 2 or not 1 <= args.horizon <= TRIAL_SECONDS*args.control_hz:
        parser.error('Check seed, learning rate, batch size and episode horizon')
    if digest(args.fit) != FIT_SHA256:
        parser.error('Incompatible dynamics')
    torch.set_num_threads(1)
    cfg = dict(vars(args), algorithm='PPO', initialization='PPO' if args.refine_ppo else 'random',
               gravity_compensated=True, scene_sha256=digest(MIT_SCENES[args.scene]), urdf=digest(URDF),
               parent_sha256=digest(args.refine_ppo) if args.refine_ppo else None,
               gamma=GAMMA**(DEFAULT_HZ/args.control_hz), gae_lambda=LAMBDA**(DEFAULT_HZ/args.control_hz),
               profile=PROFILE, fit_sha256=FIT_SHA256, gripper_sha256=digest(args.gripper),
               units=UNITS, exploration=NOISE, mujoco=mujoco.__version__, torch=str(torch.__version__),
               lift_m=.2, hold_s=1., target_s=2., code=digest(Path(__file__)),
               library_sha256=digest(args.library) if args.library else None)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    with record_run(args.output, cfg, args.refine_ppo):
        write_json(args.output/'config.json', cfg)
        with ProcessPoolExecutor(args.workers, initializer=initialize, mp_context=mp.get_context('fork'),
                                 initargs=(args.gripper, json.loads(args.fit.read_text())['parameters'],
                                           args.library, args.control_hz, args.scene, args.pad_reward,
                                           args.mix_stress, args.wide, args.centered)) as pool:
            train(pool, cfg, args.output)


if __name__ == '__main__':
    main()
