"""Offline PPO experiment: open fully, approach with wide jaws, then grasp at cube depth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .deadline_env import SpatialCubeEnv, spatial_observation
from .gpu_policy import load_actor
from .measured_control import PERIOD
from .measured_ppo import MeasuredCubeEnv
from .run_record import write_json
from .student_trial import STARTUP_SECONDS, timed_waypoint
from .timed_ppo import imitate

FULL_WIDTH = .099  # 1 mm tolerance on 100 mm mechanical opening
DEPTH = .006
HALF_SPAN = .018


class OpenFirstEnv(SpatialCubeEnv):
    episode_steps = 150
    reward_name = 'open_before_descent_close_at_depth'
    noslip = 16

    def __init__(self):
        super().__init__()
        self.model.opt.noslip_iterations = self.noslip

    def reset(self, *, seed=None, options=None):
        self.bias = np.zeros(2)
        self.open_s = self.close_s = self.ready_s = self.close_height = None
        self.ordered = False
        self.top_touch = False
        _, info = super().reset(seed=seed, options=options)
        self.home_tip = self.data.site_xpos[self.tip].copy()
        self.seed_q = self.target[:7].copy()
        self.travel = self.ramp = 0.
        self.preopen_drop = 0.
        if options and 'bias_xy' in options:
            self.bias = np.asarray(options['bias_xy'], dtype=float)
        else:
            angle = self.np_random.uniform(-np.pi, np.pi)
            self.bias = self.np_random.uniform(0, .010)*np.array([np.cos(angle), np.sin(angle)])
        return self._observe(), info

    def _contacts(self):
        grip, supported, load = super()._contacts()
        if not self.top_touch and self.first_grasp_s is None:
            for contact in self.data.contact:
                if self.box not in (contact.geom1, contact.geom2):
                    continue
                other = contact.geom2 if contact.geom1 == self.box else contact.geom1
                if (other in self.pads and contact.dist <= 0
                        and contact.pos[2] > self.data.body(self.box_body).xpos[2] + .012
                        and abs(contact.frame[2]) > .85):
                    self.top_touch = True
                    break
        return grip, supported, load

    def _observe(self):
        raw = MeasuredCubeEnv._observe(self)
        raw[:2] += self.bias
        return spatial_observation(self, raw)

    def _action_goal(self, action):
        velocity, opening = self.ik_velocity(action)
        q = self.data.qpos[self.qa]
        lead = PERIOD+self.servo_lead*self.velocity_feedforward
        lo, hi = self.limits
        servo_goal = np.clip(q+lead*velocity, lo+np.deg2rad(.1), hi-np.deg2rad(.1))
        next_q = np.clip(q+PERIOD*(servo_goal-q)/lead, lo, hi)
        next_w = self.target[7]+np.clip(opening-self.target[7], -.16*PERIOD, .16*PERIOD)
        self.travel = max(self.travel, np.max(abs(q-self.seed_q)))
        self.target = timed_waypoint(np.r_[next_q,next_w], self.target, self, PERIOD, self.ramp, self.travel)
        self.ramp = min(STARTUP_SECONDS, self.ramp+PERIOD)
        self.reference.qpos[self.qa] = q+(self.target[:7]-q)*lead/PERIOD
        return self.target[7]/2

    @property
    def q(self):
        return self.data.qpos[self.qa]

    @property
    def width(self):
        return float(-np.diff(self.data.qpos[self.fingers])[0])

    def pad_offset(self):
        return self.data.site_xpos[self.pad_sites].mean(axis=0)-self.data.body(self.box_body).xpos

    def step(self, action):
        offset = self.pad_offset()
        at_depth = -DEPTH <= offset[2] <= DEPTH and np.linalg.norm(offset[:2]) <= HALF_SPAN
        before_open = self.open_s is None
        if before_open:
            self.preopen_drop = max(self.preopen_drop, self.home_tip[2]-self.data.site_xpos[self.tip,2])
        if self.width >= FULL_WIDTH and before_open:
            self.open_s = self.steps*PERIOD
        if at_depth and self.ready_s is None and self.open_s is not None:
            self.ready_s = self.steps*PERIOD
        requested = .05*(float(action[4])+1.)
        if self.close_s is None and requested < self.width-.002:
            self.close_s = self.steps*PERIOD
            self.close_height = float(offset[2])
            self.ordered = self.open_s is not None and at_depth and self.preopen_drop <= .005
        had_top_touch = self.top_touch
        obs, reward, term, trunc, info = super().step(action)
        if self.top_touch and not had_top_touch:
            reward -= 1.
        if self.ready_s is None:
            reward -= .08*(.100-requested)/.1
            if self.open_s is None:
                reward -= .10*min(1., self.preopen_drop/.02)
        if before_open and self.open_s is not None:
            reward += .5
        if self.close_s == (self.steps-1)*PERIOD:
            reward += 1. if self.ordered else -1.
        if self.finish_s is not None and not self.table_touch:
            reward += 2.*self.ordered
            self.done, term, trunc = True, True, False
        return obs, reward, term, trunc, info


class OpeningDemo:
    """Privileged MuJoCo demonstrations for pretraining only."""
    def __init__(self, env, hold_actor=None, fast_descent=False):
        self.env = env
        self.hold_actor = hold_actor
        self.fast_descent = fast_descent
        self.open_tick = None
        self.previous = env.data.site_xpos[env.tip].copy()
        self.center = env.seen[:2]+env.bias
        self.closing = self.lifting = False
        self.opened = False

    def action(self, obs):
        e = self.env
        tip = e.data.site_xpos[e.tip].copy()
        self.opened |= e.width >= FULL_WIDTH
        if self.opened and self.open_tick is None:
            self.open_tick = e.steps
        offset = e.pad_offset()
        depth_trigger = .0048 if self.fast_descent else .004
        if self.opened and np.linalg.norm(offset[:2]) < HALF_SPAN and abs(offset[2]) < depth_trigger:
            self.closing = True
        self.lifting |= self.closing and e.grip_duration >= .008
        z = e.start_z+.001 if self.opened else e.home_tip[2]
        if self.fast_descent:
            if self.lifting:
                return self.hold_actor.predict(obs)[0]
            delta = tip - self.previous
            self.previous = tip
            action = self.hold_actor.predict(obs)[0]
            action[:2] = np.clip((self.center-tip[:2]-delta[:2])/.019, -1., 1.)
            target_z = (e.start_z if self.opened else e.home_tip[2]) + .002
            action[2] = np.clip((target_z-tip[2]-.65*delta[2])/.014, -1., 1.)
            action[4] = -.30 if self.closing else 1.
            return action
        if self.hold_actor is not None:
            if self.open_tick is None or e.steps < self.open_tick + 2:
                z = e.home_tip[2]
            if self.lifting:
                return self.hold_actor.predict(obs)[0]
        if self.lifting:
            z = e.start_z+.226
        motion = (np.r_[self.center,z]-tip-1.2*(tip-self.previous))/.024
        self.previous = tip
        wrist = -e.data.site_xmat[e.tip].reshape(3,3)[:,0]
        cube_axis = e.data.body(e.box_body).xmat.reshape(3,3)[:,0]
        yaw = np.arctan2(cube_axis[1],cube_axis[0])-np.arctan2(wrist[1],wrist[0])
        yaw = (yaw+np.pi/4) % (np.pi/2)-np.pi/4
        return np.clip(np.r_[motion, 0. if self.lifting else 3*yaw, -.34 if self.closing else 1.],-1.,1.).astype('f')


def init_worker():
    global env
    env = OpenFirstEnv()


def rollout(job):
    seed, path, layout, bias, teacher_mix, trace, *source = job
    options = {}
    if layout is not None:
        options['box_xy_yaw'] = layout
    if bias is not None:
        options['bias_xy'] = bias
    obs, _ = env.reset(seed=seed,options=options)
    actor = load_actor(path).eval()
    hold_actor = load_actor(source[0]).eval() if source and source[0] is not None else None
    teacher = OpeningDemo(env, hold_actor, len(source) > 1 and source[1]) if teacher_mix is not None else None
    rand = np.random.default_rng(seed)
    samples, frames = [], []
    peak = env.width
    if trace:
        frames.append(env.data.qpos.copy())
    while not env.done:
        if teacher is not None:
            label = teacher.action(obs)
            target = label.copy()
            if target[4] == 1.:
                target[4] = 1.2  # Encourage saturation at the physical opening limit.
            samples.append((obs.copy(), target))
            action = label if rand.random() < teacher_mix else actor.predict(obs)[0]
        else:
            action = actor.predict(obs)[0]
        obs, *_ = env.step(action)
        peak = max(peak,env.width)
        if trace:
            frames.append(env.data.qpos.copy())
    if trace:
        np.savez_compressed(trace,qpos=frames,dt=PERIOD,z0=env.start_z)
    finish = env.finish_s
    clean = finish is not None and not (env.table_touch or env.top_touch)
    result = dict(seed=seed,layout=env.initial_box_xy_yaw,bias_xy=env.bias.tolist(),peak_width=peak,
                  open_s=env.open_s,preopen_drop_m=env.preopen_drop,close_s=env.close_s,
                  close_height_m=env.close_height,depth_s=env.ready_s,ordered=bool(env.ordered),
                  grasp_s=env.first_grasp_s,lift_s=env.first_height_s,finish_s=finish,
                  hold_s=env.best_hold_s,top_touch=env.top_touch,table=env.table_touch,clean_hold=clean,
                  under2=clean and finish<2.,ordered_under2=bool(clean and finish<2. and env.ordered))
    return (result,samples) if teacher is not None else result


def rank(rows):
    return (sum(r['ordered_under2'] for r in rows),
            sum(r['clean_hold'] and r['ordered'] for r in rows),
            sum(r['ordered'] and not r['table'] for r in rows),
            sum(r['hold_s'] for r in rows if not r['table']))


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--parent-lift-demo', action='store_true',
                        help='Distill the frozen original lifting behavior into the new actor after contact')
    parser.add_argument('--fast-descent', action='store_true', help='Distill a prompt descent after full opening')
    parser.add_argument('--lift-demo', type=Path, help='Frozen policy for lift and hold demonstration labels')
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed-offset', type=int, default=0)
    args=parser.parse_args()
    if args.fast_descent and not (args.parent_lift_demo or args.lift_demo):
        parser.error('fast descent needs a lift demonstration policy')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(456)
    actor=load_actor(args.parent)
    scene_file = args.parent.parent / 'measured.json'
    if not scene_file.exists():
        scene_file = args.parent.parent / 'config.json'
    layout=json.loads(scene_file.read_text())['layout']
    def save(name,policy,steps):
        path=out/(name+'.pt')
        torch.save(dict(policy=policy.state_dict(),steps=steps,simulation_profile='SpatialCubeEnv',
                        training_experiment=OpenFirstEnv.reward_name),path)
        return path
    heldout=list(range(119800+args.seed_offset,119824+args.seed_offset))
    validation=list(range(117400+args.seed_offset,117412+args.seed_offset))
    write_json(out/'config.json',dict(parent=str(args.parent),validation=validation,heldout=heldout,
               layout=layout,rounds=args.rounds,workers=args.workers,bias_radius_m=.010,period=PERIOD,
               horizon_s=3.,full_open_m=FULL_WIDTH,close_depth_tolerance_m=DEPTH,
               max_descent_before_open_m=.005,reward=OpenFirstEnv.reward_name,solver_noslip=16, learning_rate=args.lr,fast_descent=args.fast_descent,
               lift_demo=str(args.lift_demo) if args.lift_demo else None, parent_lift_demo=args.parent_lift_demo,seed_offset=args.seed_offset))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('fork'),initializer=init_worker) as pool:
        def validate(path):
            return list(pool.map(rollout,[(s,path,None,None,None,None) for s in validation]))
        warm=args.parent
        best=None
        samples=[]
        for i,fraction in enumerate([1.,.7,.3,.08]):
            jobs=[(112000+args.seed_offset+100*i+k,warm,None,None,fraction,None,
                   args.lift_demo or (args.parent if args.parent_lift_demo else None), args.fast_descent) for k in range(48)]
            for _, batch in pool.map(rollout,jobs):
                samples.extend(batch)
            imitate(actor,samples,56+i,55 if i==0 else 22)
            warm=save('warm_'+str(i+1),actor,actor.num_timesteps)
            rows=validate(warm)
            print(warm.stem,rank(rows),flush=True)
            if best is None or rank(rows)>best:
                best,warm_best=rank(rows),warm
        vec=SubprocVecEnv([OpenFirstEnv]*args.workers,start_method='fork')
        try:
            parent=load_actor(warm_best)
            model=PPO('MlpPolicy',vec,device='cpu',seed=117,learning_rate=args.lr,n_steps=128,
                      batch_size=128,n_epochs=4,gamma=.99,use_sde=True,sde_sample_freq=4)
            model.policy.load_state_dict(parent.state_dict())
            with torch.no_grad():
                model.policy.log_std.fill_(-3.8)
            best=None
            for i in range(args.rounds):
                model.learn(total_timesteps=args.workers*128,reset_num_timesteps=False)
                path=save('ppo_'+str(i+1),model.policy,parent.num_timesteps+model.num_timesteps)
                rows=validate(path)
                write_json(out/(path.stem+'_validation.json'),rows)
                print(path.stem,rank(rows),flush=True)
                if best is None or rank(rows)>best:
                    best,chosen=rank(rows),path
            (out/'student.pt').write_bytes(chosen.read_bytes())
            write_json(out/'selection.json',dict(warm=warm_best.name,ppo=chosen.name,steps=model.num_timesteps))
        finally:
            vec.close()
        for label,path in [('original',args.parent),('open_first',out/'student.pt')]:
            jobs=[(s,path,None,None,None,None) for s in heldout]
            # Signed offsets in base XY (along the closing direction in the recorded grasp).
            for mm in [0,10,-10]:
                jobs.append((123000,path,layout,[0,mm*.001],None,out/f'{label}_{mm}mm.npz'))
            write_json(out/(label+'_evaluation.json'),list(pool.map(rollout,jobs)))


if __name__=='__main__':
    main()
