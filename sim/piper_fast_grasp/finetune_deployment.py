"""Offline imitation fine-tuning using Brian's Student observation, IK and command limiter.

Run as a module inside the FoundationPose preview environment, with the same
PYTHONPATH as scripts/student_right preview. No hardware interfaces are opened.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import student_trial
from .gpu_policy import load_actor
from .student_right import ROOT, Controller
from .student_trial import PERIOD, StudentTrial
from student_feedback import Feedback


TRAINING_PARENT = ROOT / "outputs/pose_student/d435_cube40_ik_01/student.pt"


def label_action(env, lift):
    data = env.data
    center = data.body(env.box_body).xpos
    delta = center-data.site_xpos[env.tip]
    wrist_x = -data.site_xmat[env.tip].reshape(3, 3)[:, 0]
    box_x = data.xmat[env.box_body].reshape(3, 3)[:, 0]
    angle = np.arctan2(box_x[1], box_x[0])-np.arctan2(wrist_x[1], wrist_x[0])
    angle = (angle+np.pi/4) % (np.pi/2)-np.pi/4
    close = lift or (-delta[2] < .028 and np.linalg.norm(delta[:2]) < .013)
    width = .025 if close else .058
    delta[2] += .063 if lift else .008
    return np.r_[delta/max(.009, max(abs(delta))), np.clip(4*angle, -1., 1.), width/.05-1].astype('float32')


class Episode:
    def __init__(self, ctrl, seed, layout):
        self.seed = seed
        self.ctrl = ctrl
        env = self.env = ctrl.env
        env.reset(seed=seed, options={'box_xy_yaw': layout} if layout is not None else None)
        self.clock = 100.
        self.js = False
        self.target = self.actual()
        self.pose = env.data.joint('box_free').qpos.copy()
        self.origin = self.pose[:3].copy()
        self.pose_time = self.clock
        self.grip_streak = self.max_streak = self.max_rise = 0.
        self.hold_time = self.max_hold = 0.
        self.contact_latched = False
        self.lifted = False
        self.trace = []

    def actual(self):
        env = self.env
        d = env.data
        return np.r_[d.qpos[env.qa], d.qpos[env.fingers[0]]-d.qpos[env.fingers[1]]]

    def rpc(self, op, **fields):
        actual = self.actual()
        if op == 'start':
            self.js = True
            return actual.tolist()
        if op == 'target':
            target = np.asarray(fields['target'])
            if max(abs(target[:7]-actual[:7])) > .0125 or abs(target[7]-actual[7]) > .0025:
                raise ValueError('跟踪误差超过部署指令桥限值')
            self.trace.append([actual.tolist(), target.tolist()])
            self.target = target
        elif op == 'hold':
            self.js = False
            self.target = actual
        elif op != 'observe':
            raise ValueError(op)

    def feedback(self):
        env = self.env
        actual = self.actual()
        cal = self.ctrl.cal
        load = np.max(np.abs(env.data.actuator_force[env.jaws]))
        effort = cal['onset_effort_N'] + (cal['loaded_effort_N']-cal['onset_effort_N'])*np.clip(load/cal['simulated_amplitude'],0,1)
        return Feedback(actual[:7].tolist(), env.data.qvel[env.dofs].tolist(), actual[7], effort,
                        not self.js, self.clock, js_ready=self.js)

    def advance(self):
        env = self.env
        data = env.data
        h = env.model.opt.timestep
        for _ in range(round(PERIOD/h)):
            data.ctrl[env.arm] = self.target[:7]+data.qfrc_bias[env.dofs]/env.kp
            data.ctrl[env.jaws] = [self.target[7]/2, -self.target[7]/2]
            mujoco.mj_step(env.model, data)
            grip, supported, _ = env._contacts()
            rise = data.body(env.box_body).xpos[2]-self.origin[2]
            self.grip_streak = self.grip_streak+h if grip else 0.
            self.max_streak = max(self.max_streak, self.grip_streak)
            self.contact_latched |= self.grip_streak >= .015
            self.max_rise = max(self.max_rise, rise)
            secure = grip and not supported and rise >= .02
            self.lifted |= secure
            self.hold_time = self.hold_time+h if secure and not self.js else 0.
            self.max_hold = max(self.max_hold, self.hold_time)

    def run(self, actor, beta, collect, save_trace):
        env = self.env
        rng = np.random.default_rng(self.seed)
        samples = []
        def predict(obs):
            label = label_action(env, self.contact_latched)
            if collect:
                samples.append((obs.copy(), label))
            action = label if rng.random() < beta else actor.predict(obs)[0]
            return action, None
        self.ctrl.actor = SimpleNamespace(predict=predict)
        area = SimpleNamespace(center=np.r_[env.layout_center,.020], half_span=np.array([.025,.045]))
        trial = StudentTrial(self.ctrl, area, self.rpc)
        with patch.object(student_trial, 'time', SimpleNamespace(monotonic=lambda: self.clock)):
            try:
                trial.start('run', self.feedback(), self.pose, self.pose_time)
                for i in range(370):
                    self.clock += PERIOD
                    if i == 0 or i*30//50 != (i-1)*30//50:
                        self.pose = env.data.joint('box_free').qpos.copy()
                        self.pose_time = self.clock
                    trial.tick(self.feedback(), self.pose, self.pose_time)
                    if trial.mode == 'done':
                        break
                    self.advance()
                reason = trial.status
            except ValueError as exc:
                reason = str(exc)
                trial.stop(reason, terminal=True)
        return dict(seed=self.seed, layout=env.initial_box_xy_yaw, actions=trial.steps,
                    grasp=bool(self.max_streak >= .06), peak_mm=round(1000*self.max_rise,2),
                    bilateral_20mm=bool(self.lifted), hold_s=round(self.max_hold,3),
                    passed=bool(reason.startswith('Measured lift') and self.max_hold >= 1.-1e-8),
                    reason=reason), samples, self.trace if save_trace else []


def worker_init():
    global controller
    torch.set_num_threads(1)
    controller = Controller(TRAINING_PARENT)


def rollout(task):
    seed, layout, path, beta, collect, save_trace = task
    episode = Episode(controller, seed, layout)
    return episode.run(load_actor(path).eval(), beta, collect, save_trace)


def fit(actor, samples, epochs, seed):
    # Normalize for optimization and fold the transform back into the existing
    # first layer so the saved 25-input actor keeps its deployment API.
    x,y = (torch.from_numpy(np.stack(a)) for a in zip(*samples))
    mu, scale = x.mean(0), x.std(0).clamp_min(.005)
    x = (x-mu)/scale
    first = actor.mlp_extractor.policy_net[0]
    with torch.no_grad():
        first.bias.add_(first.weight @ mu)
        first.weight.mul_(scale)
    optim = torch.optim.Adam([*actor.mlp_extractor.policy_net.parameters(), *actor.action_net.parameters()], lr=.0008)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=gen).split(256):
            out = actor.action_net(actor.mlp_extractor.policy_net(x[batch]))
            loss = (out-y[batch]).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        first.weight.div_(scale)
        first.bias.sub_(first.weight @ mu)


def run(out, workers, measured):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy = load_actor(TRAINING_PARENT)
    measured_layout = json.loads(measured.read_text())['xy_yaw']
    validation = list(range(70000,70008))
    heldout = list(range(90000,90016))
    def save_json(name, value):
        (out/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    save_json('config.json', dict(parent=str(TRAINING_PARENT), sha256=sha256(TRAINING_PARENT.read_bytes()).hexdigest(),
              scene='d435-right-cube', geometry_teacher=True, perception='30 Hz MuJoCo pose',
              sim_hold='measured opening and joints, position servo with bias compensation',
              train_start=42000, validation=validation, heldout=heldout, measured_layout=measured_layout))
    all_samples = []
    best_score = None
    current = TRAINING_PARENT
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork'),
                             initializer=worker_init) as pool:
        def batch(seeds, policy_path, *, beta=0., collect=False, final=False):
            return list(pool.map(rollout, [(s,measured_layout if s==123000 else None,policy_path,beta,collect,final)
                                            for s in seeds]))
        def evaluate(name, path):
            rows = batch([123000,*heldout],path,final=True)
            save_json(name+'.json', [r for r,_,_ in rows])
            np.savez_compressed(out/(name+'_paths.npz'), **{str(r['seed']):np.asarray(p) for r,_,p in rows})
        for index,beta in enumerate([1., .65, .25, 0.]):
            seeds = range(42000+24*index,42000+24*(index+1))
            rows = batch(seeds,current,beta=beta,collect=True)
            for _,samples,_ in rows:
                all_samples.extend(samples)
            fit(policy, all_samples, 42 if index==0 else 24, 55+index)
            candidate=out/f'round_{index+1}.pt'
            torch.save(dict(policy=policy.state_dict(), steps=policy.num_timesteps,
                            distillation_samples=len(all_samples)),candidate)
            results=[r for r,_,_ in batch(validation,candidate)]
            save_json(f'validation_{index+1}.json',results)
            score=(sum(r['passed'] for r in results),sum(r['bilateral_20mm'] for r in results),
                   sum(r['grasp'] for r in results),sum(min(20.,r['peak_mm']) for r in results))
            print('round',index+1,'labels',len(all_samples),'validation',score,flush=True)
            current=candidate
            if best_score is None or score>best_score:
                best_score=score
                (out/'student.pt').write_bytes(candidate.read_bytes())
                save_json('selection.json',dict(round=index+1, validation_score=score))
        evaluate('baseline', TRAINING_PARENT)
        evaluate('candidate', out/'student.pt')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--measured', type=Path, required=True)
    parser.add_argument('--workers',type=int, default=6)
    args=parser.parse_args()
    run(args.output, args.workers, args.measured)
