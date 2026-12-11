"""GPU-resident gSDE PPO fine-tuning for the 5D NERO task."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
import torch
import warp as wp

from . import POSE_CONFIG
from .gpu_env import GpuLift
from .gpu_policy import load_actor
from .env import VerticalLift20Env
from .model import SCENES
from .run_record import record_run, write_json, write_status


def logprob(action,mean,variance):
    return -.5*((action-mean).square()/variance + variance.log() + math.log(2*math.pi)).sum(-1)


def measure(n,policy,scene,tracker=None):
    env = GpuLift(n,scene=scene,tracker=tracker)
    obs = env.obs
    with torch.no_grad():
        for _ in range(4):
            obs,*_ = env.step(policy.action_net(policy.mlp_extractor.policy_net(obs)))
        torch.cuda.synchronize()
        tic = perf_counter()
        for _ in range(96):
            obs,*_ = env.step(policy.action_net(policy.mlp_extractor.policy_net(obs)))
        torch.cuda.synchronize()
        speed = n*96/(perf_counter()-tic)
        if not obs.isfinite().all() or env.overflow.numpy()[0]:
            raise RuntimeError(f'invalid batched physics for {n} envs')
        return speed


def run(args):
    torch.manual_seed(args.seed)
    out = args.output
    if args.bench:
        policy = load_actor(args.resume).cuda()
        out.mkdir(parents=True, exist_ok=True)
        speeds = {}
        for n in args.bench:
            speeds[n] = measure(n,policy,SCENES[args.scene],args.tracker)
            print('NERO physical rollout benchmark',n,speeds[n],flush=True)
        write_json(out/'gpu_benchmark.json', speeds)
        return
    n = args.envs
    horizon = 64
    size = n*horizon
    if args.seconds is None and args.steps is None:
        args.steps = 2097152
    if (args.steps is not None and (args.steps <= 0 or args.steps % size)) or size%512:
        raise ValueError('Use complete rollouts and batches.')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("Duration must be finite and positive")
    cfg = dict(**POSE_CONFIG,task='lift20',physics='mujoco_warp',device='cuda:0',seed=args.seed,n_envs=n,
               steps=args.steps or 0,training_seconds=args.seconds,layout_scale=args.layout_scale,n_steps=horizon,rollout_size=size,
               eval_seeds=list(range(10000,10032)),reward=VerticalLift20Env.reward_name,
               contact_region='inner_pad',liftoff_clearance_m=.01,lift_target_m=.2,resume=str(args.resume),
               drift_deadband_m=.003,drift_cost_per_m_s=20.,use_sde=True,sde_sample_freq=8,
               learning_rate=.0001,gamma=.995,gae_lambda=.95,batch_size=512,n_epochs=4,
               action_dim=5,observation_dim=25,scene=args.scene)
    cfg['arm_controller'] = args.tracker.parent.name if args.tracker else 'IK'
    if args.tracker:
        cfg['frozen_tracker'] = str(args.tracker.resolve())
    if args.eval_layouts:
        cfg['eval_layouts'] = str(args.eval_layouts.resolve())
        cfg['eval_seeds'] = [r['seed'] for r in json.loads(args.eval_layouts.read_text())]
    if (out/'baseline.json').is_file():
        baseline_seeds = [r['seed'] for r in json.loads((out/'baseline.json').read_text())]
        if args.eval_layouts and cfg['eval_seeds'] != baseline_seeds:
            raise ValueError('Baseline and declared evaluation seeds differ')
        cfg['eval_seeds'] = baseline_seeds
    out.mkdir(parents=True, exist_ok=True)
    with record_run(out, cfg, args.resume):
        train(args, cfg)


def train(args, cfg):
    out = args.output
    policy = load_actor(args.resume).cuda()
    initial = policy.num_timesteps
    cfg['initial_timesteps'] = initial
    n = cfg['n_envs']
    horizon = cfg['n_steps']
    size = cfg['rollout_size']

    def save(name,step):
        tmp = out/(name+'.tmp')
        torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),steps=step),tmp)
        tmp.replace(out/(name+'.pt'))
    optimizer = torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'],eps=1e-5,fused=True)
    previous = torch.load(args.resume,map_location='cpu').get('optimizer') if args.resume.suffix == '.pt' else None
    if previous is not None:
        optimizer.load_state_dict(previous)
    cfg['resumed_optimizer'] = previous is not None
    write_json(out/'config.json', cfg)
    save('latest',initial)
    write_status(out, 'warmup', initial)
    policy.train()
    env = GpuLift(n,args.layout_scale,SCENES[args.scene],tracker=args.tracker)
    obs = env.obs
    fields = ('success','lost','touched_both','best_lift_m','first_grasp_s','first_liftoff_s','l')
    steps = initial
    with (out/'monitor.csv').open('w') as f:
        f.write('#{}\n')
        writer = csv.DictWriter(f,fieldnames=(*fields,'best_alignment_m'))
        writer.writeheader()
        torch.cuda.synchronize()
        started = perf_counter()
        while True:
            obs_buf,actions,logps,values,rewards,ends,stats = ([] for _ in range(7))
            with torch.no_grad():
                for t in range(horizon):
                    if t%8==0:
                        noise = torch.randn(n,64,5,device='cuda')*policy.log_std.exp()
                    mean,var,features = policy.distribution(obs)
                    action = mean + (features.unsqueeze(1)@noise).squeeze(1)
                    obs_buf.append(obs)
                    actions.append(action)
                    logps.append(logprob(action,mean,var))
                    values.append(policy.value(obs))
                    obs,r,done,timeout,terminal,metrics = env.step(action)
                    rewards.append(r+.995*timeout*policy.value(terminal))
                    ends.append(done)
                    stats.append(metrics)
                following = policy.value(obs)
                advantages = []
                gae = torch.zeros_like(following)
                for t in reversed(range(horizon)):
                    active = ~ends[t]
                    delta = rewards[t]+.995*active*following-values[t]
                    gae = delta+.995*.95*active*gae
                    advantages.append(gae)
                    following = values[t]
                adv = torch.cat(advantages[::-1])
                ret = adv+torch.cat(values)
                X,A,old = map(torch.cat,(obs_buf,actions,logps))
            for _ in range(4):
                perm = torch.randperm(size,device='cuda')
                for ix in perm.split(512):
                    mean,var,_ = policy.distribution(X[ix])
                    ratio = (logprob(A[ix],mean,var)-old[ix]).exp()
                    a = adv[ix]
                    a = (a-a.mean())/(a.std()+1e-8)
                    actor_loss = -torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
                    loss = actor_loss + .5*(policy.value(X[ix])-ret[ix]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(),.5)
                    optimizer.step()
            if not torch.isfinite(loss).item() or not obs.isfinite().all().item() or env.overflow.numpy()[0]:
                raise RuntimeError('Nonfinite rollout/update or contact capacity exhausted')
            table = torch.cat(stats)
            for _,win,lost,touch,lift,g,off,elapsed in table[table[:,0]>0].tolist():
                writer.writerow(dict(zip(fields,(bool(win),bool(lost),bool(touch),lift,g or '',off or '',round(elapsed/.02)))))
            f.flush()
            steps += size
            elapsed = perf_counter()-started
            rate = (steps-initial)/elapsed
            write_status(out, 'training', steps, rate=rate, elapsed_s=elapsed)
            print('trained',steps-initial,round(elapsed,1),'seconds',round(rate),'steps/s',flush=True)
            finished = elapsed >= args.seconds if args.seconds is not None else steps-initial >= args.steps
            if (steps-initial)%65536 == 0 or finished:
                save('latest',steps)
            if finished:
                break
        seconds = perf_counter()-started
        save('policy',steps)
        cfg['steps'] = steps-initial
        write_json(out/'config.json', cfg)
        write_json(out/'timing.json', dict(steps=steps-initial, seconds=seconds, steps_per_second=(steps-initial)/seconds))
        write_status(out, 'final_eval', steps, rate=(steps-initial)/seconds, elapsed_s=seconds)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--tracker',type=Path,help='Frozen reference-feature TCP controller (default: IK)')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--eval-layouts',type=Path,help='Predeclared evaluation layouts, recorded for paired runs')
    p.add_argument('--output',type=Path,required=True)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument('--steps',type=int)
    budget.add_argument('--seconds',type=float)
    p.add_argument('--layout-scale',type=float,choices=(1.,2.),default=1.)
    p.add_argument('--scene',choices=SCENES,default='original')
    p.add_argument('--envs',type=int,default=256)
    p.add_argument('--bench',nargs='+',type=int)
    run(p.parse_args())
