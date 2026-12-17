"""Paired parameter-space PPO in full MuJoCo-Warp grasp trials, including no-push."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from .compliant_eval import BASE
from .compliant_gpu import Worlds
from .continuous_policy import Continuous, ENCODER, INPUTS, OUTPUTS, ROOT, STUDENT, VERSION, encode, encoder
from .mit_student import digest, load
from .timing_ppo import update

BANK = ROOT/'compliant_transit_04/states.npz'


class Feedback:
    """Carry the unforced twin across commands, like the Legion receipt observer."""
    def __init__(self, w, net):
        self.net = net
        w.free_q[:, 7:] = w.q[:, 7:]
        w.free_v.zero_()
        w.free_warm.zero_()
        w.free_ctrl[:, 7:] = w.q[:, 14:]
        self.history = []
        self.q = [w.q[:, 7:14].clone()]*3
        self.ref = [w.free_q[:, 7:14].clone()]*3
        self.policy = Continuous(w.q)

    def step(self, w, t, action, tilt, applied):
        # Read the feedback preceding this command. Its receipt feeds the NEXT decision.
        q, ref = w.q[:, 7:14].clone(), w.free_q[:, 7:14].clone()
        v = (q-self.q.pop(0))/.030
        v0 = (ref-self.ref.pop(0))/.030
        self.q.append(q)
        self.ref.append(ref)
        w.advance(action, tilt, applied)
        target = w.ctrl[:, :7]
        w.free_ctrl[:, :7] = target
        for _ in range(10):
            wp.capture_launch(w.prediction)
        times = q.new_full((w.n, 2), t*.01)
        row = torch.cat((q, v, target, times, q-ref, v-v0), 1)
        self.history.append(row)
        self.history = self.history[-7:]
        if len(self.history) >= 5:
            self.policy.push(*encode(self.net, torch.stack(self.history, 1)))


def scenarios(w, n, validation):
    # All snapshots are at t=0. A previous Student never controls an approach.
    starts = torch.where(w.bank['start']==0)[0]
    pool = starts[-384:] if validation else starts[:-384]
    ids = pool[torch.arange(n, device='cuda') % len(pool)] if validation else pool[
        torch.randint(len(pool), (n,), device='cuda')]
    direction = torch.nn.functional.normalize(torch.randn(n, 3, device='cuda'), dim=1)
    axis = torch.arange(n, device='cuda') % 6
    direction[::2] = torch.eye(3, device='cuda')[(axis[::2]//2)]*torch.sign(direction[::2].sum(1, keepdim=True))
    mag = torch.rand(n, device='cuda')*20
    onset = torch.randint(0, 99, (n,), device='cuda')
    length = torch.randint(1, 201, (n,), device='cuda')
    if validation:
        mag = mag.new_tensor([2, 5, 10, 14, 18, 20])[(torch.arange(n, device='cuda')//4)%6]
        length = length.new_tensor([20, 50, 100, 200])[torch.randperm(n, device='cuda')%4]
    mag[::5] = 0.
    return ids, direction, mag, onset, length


@torch.no_grad()
def run(w, net, mean, sigma, horizon, validation=False, softness=0.):
    # Train on antithetic pairs and a nominal unforced reference. Evaluate against the
    # unchanged Student under the same push, plus the same unforced reference.
    n = w.n//3
    ids, direction, mag, onset, length = scenarios(w, n, validation)
    w.reset(ids.repeat(3))
    eps = torch.randn(n, OUTPUTS*INPUTS, device='cuda')
    eps = torch.cat((eps, -eps))
    weights = mean+sigma*eps
    if validation:
        weights[n:] = 0.
    weights = torch.cat((weights, torch.zeros_like(weights[:n]))).view(-1, OUTPUTS, INPUTS)
    sensor = Feedback(w, net)
    along_sum = cost = recovery = effort = tracking = torch.zeros(2*n, device='cuda')
    steady = best = torch.zeros(w.n, device='cuda')
    low = high = w.q[:, :3].clone()
    for t in range(horizon):
        x = w.observe()
        raw, tilt = w.prior(x)
        cmd = sensor.policy.action(weights, x, raw)
        pulse = (onset <= t) & (t < onset+length) & (mag > 0)
        force = direction*(mag*pulse)[:, None]
        sensor.step(w, t, cmd, tilt, torch.cat((force, force, torch.zeros_like(force))))
        # Only the reward sees the push, its timing and the paired counterfactual.
        displacement = w.tip[:2*n]-w.tip[2*n:].repeat(2, 1)
        along = (displacement*direction.repeat(2, 1)).sum(1)
        goal = .030*torch.tanh(mag/8.)
        distance = (displacement-direction.repeat(2, 1)*goal.repeat(2)[:, None]).norm(dim=1)
        scale = (pulse/length).repeat(2)
        # Reward active yielding separately from the passive response of the MIT joints.
        if softness:
            change = cmd[:2*n, :3] - raw[:2*n, :3]
            desired = direction * (.0018*torch.tanh(mag/8.))[:, None]
            tracking = tracking + scale*((change-desired.repeat(2,1))/.002).square().sum(1)
        cost = cost+scale*torch.tanh(distance/.030)
        along_sum = along_sum+scale*along
        since = t-onset-length
        recovery = recovery+((since >= 10) & (since < 40) & (mag > 0)).repeat(2)*(
            displacement.norm(dim=1)/.04).tanh()/30.
        effort = effort+((cmd[:2*n, :3]-raw[:2*n, :3])*100).square().sum(1)
        pos = w.q[:, :3]
        low, high = torch.minimum(low, pos), torch.maximum(high, pos)
        reset = (steady == 0) | ((high-low).norm(dim=1) > .003)
        low = torch.where(reset[:, None], pos, low)
        high = torch.where(reset[:, None], pos, high)
        grasp = (w.s[:, 2] >= 10) & (pos[:, 2] >= w.z0+.2)
        after = ((mag == 0) | (t >= onset+length)).repeat(3)
        steady = torch.where(grasp & after, torch.where(reset, 1, steady+1), 0)
        best = torch.maximum(best, steady)
    if w.overflow.numpy()[0] or not torch.isfinite(w.q).all():
        raise RuntimeError('Simulation overflow')
    win = ((best >= 101) & ~w.invalid)[:2*n]
    reward = (2.*win + .4*(best[:2*n]/101.).clamp_max(1.)-.6*w.invalid[:2*n]
              -3.*cost-.45*recovery-.003*effort-softness*tracking)
    stats = []
    for j in range(2):
        part = slice(j*n, (j+1)*n)
        row = {}
        for name, mask in [('clean',mag==0), ('push',mag>0), ('long',(mag>0)&(length>=100))]:
            row[name] = [int(win[part][mask].sum()), int(mask.sum())]
        row.update(along_mm=round(float(along_sum[part][mag>0].mean()*1000),3),
                   cost=round(float(cost[part].mean()),5), reward=round(float(reward[part].mean()),5))
        stats.append(row)
    return eps, reward, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--pairs', type=int, default=384)
    p.add_argument('--iters', type=int, default=16)
    p.add_argument('--horizon', type=int, default=440)
    p.add_argument('--seed', type=int, default=33191)
    p.add_argument('--softness', type=float, default=0.)
    args = p.parse_args()
    if args.horizon < 300 or not 6 <= args.pairs <= 384:
        p.error('Use at least 300 steps for the full push and 6–384 distinct validation layouts')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    w = Worlds(3*args.pairs, BASE, BANK)
    w.actor = load(STUDENT).requires_grad_(False).cuda()
    w.enable_prediction()
    net = encoder().cuda()
    mean = torch.zeros(OUTPUTS*INPUTS, device='cuda')
    start = monotonic()
    for i in range(args.iters+1):
        if i%4 == 0 or i == args.iters:
            torch.save(dict(version=VERSION, actor=mean.cpu().view(OUTPUTS,INPUTS), iteration=i,
                            student=digest(STUDENT), encoder=digest(ENCODER), config=vars(args)|dict(out=str(args.out))),
                       args.out/f'ppo_{i:03}.pt')
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(6418)
                _, _, stats = run(w, net, mean, 0., args.horizon, True)
                print(json.dumps(dict(step=i, eval=stats, elapsed=round(monotonic()-start,2))), flush=True)
        if i == args.iters:
            break
        sigma = .09*(1.-.7*i/args.iters)
        eps, returns, stats = run(w, net, mean, sigma, args.horizon, softness=args.softness)
        mean += sigma*update(eps, returns)
        print(json.dumps(dict(step=i+1, train=stats[0], norm=float(mean.norm()),
                              elapsed=round(monotonic()-start,2))), flush=True)


if __name__ == '__main__':
    main()
