"""Independent CPU MuJoCo grasp stress test. Never launches hardware or the TUI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import residual_eval as ev
from .legion_audit import checkpoint, inference
from .legion_data import T, ACK, Q, V, U, records
from .legion_observer import V7
from .residual_observer import measurements
from .residual_policy import TRANSIT_WINDOW
from .residual_student import ResidualStudent


class Sampled(ResidualStudent):
    """Keep V7's actor, admittance, IK, and 100 Hz control clock. Change only its load input."""
    def __init__(self, root, kind, seed):
        super().__init__(ev.BASE,V7,ev.env,fine=True,wrist_reserve=True)
        self.kind = kind
        self.net,self.ck = checkpoint(root/'aug05c3/observer.pt')
        self.old,self.original = self.estimator,self.free
        self.free = None
        self.estimator = lambda _: self.output*.1
        self.twin = mujoco.MjData(self.env.model)
        self.age = []
        for seq in records(root,'test').values():
            self.age.extend(np.rint(1000*(seq[:,ACK]-seq[:,T])).astype(int)+2)
        rng = np.random.default_rng(seed+407)
        self.age = np.roll(self.age,int(rng.integers(len(self.age))))
        self.span = rng.integers(25,32,size=(1200,4))[:,[0,0,1,1,2,2,3]]
        self.lag = rng.integers(0,3,size=(1200,4))[:,[0,0,1,1,2,2,3]]
        self.measured = None

    def sample_position(self):
        if self.measured is not None:
            self.measured.append(self.env.data.qpos[self.env.qa].copy())

    def reset_sensor(self,state):
        self.measured = [np.asarray(state.q).copy()]
        self.simulated = [np.asarray(state.q).copy()]
        self.series = []
        self.ticks = 0
        self.output = torch.zeros(1,3)
        e,d = self.env,self.twin
        mujoco.mj_resetData(e.model,d)
        d.joint('box_free').qpos[:3] = [2.,2.,1.]
        d.qpos[e.qa] = d.ctrl[e.arm] = state.q
        d.qpos[e.fingers] = d.ctrl[e.jaws] = [.5*state.width,-.5*state.width]

    def feedback_model(self):
        e,d = self.env,self.twin
        i = self.ticks
        self.ticks += 1
        if i:
            # The plant has executed the preceding command, including any jaw slew.
            d.ctrl[e.arm] = e.target[:7]
            self.series[-1][U] = e.target[:7]
            for _ in range(10):
                mujoco.mj_step(e.model,d)
                self.simulated.append(d.qpos[e.qa].copy())
        if len(self.measured)!=len(self.simulated):
            raise ValueError('Arm sensor and reference clock disagree')
        t = max(0,10*i-int(self.age[i%len(self.age)]))
        self.output.zero_()
        if self.series and t<=round(self.series[-1][T]*1000):
            return
        # The controller gets the preceding angular observations only. Use a
        # past sample for each pair of encoders and quantize before differencing.
        k = np.maximum(0,t-self.lag[i])
        def read(indices):
            pos = np.array([self.measured[step][j] for j,step in enumerate(indices)])
            return np.deg2rad(np.round(np.rad2deg(pos),3))
        q = read(k)
        v = (q-read(np.maximum(0,k-self.span[i])))*1000/self.span[i]
        q0 = self.simulated[t]
        v0 = (q0-self.simulated[max(0,t-28)])*(1000/28)
        self.series.append(np.r_[q,v,np.zeros(7),t*.001,max(0,10*i-2)*.001,q-q0,v-v0])
        if self.kind=='legacy':
            if len(self.series)<2 or abs(t-round(self.series[-2][T]*1000)-10)>=1:
                return
            last = self.series[-2]
            vel = self.original.velocity(last[Q],last[V],last[U],.076)
            feat = measurements(*(torch.tensor(s[None],dtype=torch.float32)
                                  for s in (last[Q],last[V],last[U],v,vel)))
            self.output.copy_(10*self.old(feat))
        else:
            n = self.ck['history']+self.ck.get('confirm',1)
            if len(self.series)>=self.ck['history']:
                data = torch.tensor(np.stack(self.series[-n:])[None],dtype=torch.float32)
                estimate,score,valid = inference(self.net,self.ck,data)
                if valid[0,-1] and score[0,-1]>=self.ck['threshold']:
                    self.output.copy_(estimate[:,-1])

    @torch.no_grad()
    def predict(self,state,pose,*,previous_opening=None):
        if self.progress is None:
            self.reset_sensor(state)
        if self.progress is None or self.clock<TRANSIT_WINDOW or self.response.mix[0]>0:
            self.feedback_model()
        return super().predict(state,pose,previous_opening=previous_opening)

def job(data):
    root,kind,seed,duration,onset = data
    cases = ['clean']+['touch'+str(n) for n in (2,5,10,14,18,20)]
    if kind in ('ideal','zero'):
        ctrl = ev.make_controller(V7,None,False,fine=True,wrist_reserve=True)
        if kind=='zero':
            ctrl.free = None
            ctrl.estimator = lambda x:x.new_zeros((1,3))
    else:
        ctrl = Sampled(root,kind,seed)
    contacts = ev.env._contacts
    def sample():
        if isinstance(ctrl,Sampled):
            ctrl.sample_position()
        return contacts()
    predict = ctrl.predict
    anchors = []
    def observe(*args,**kwargs):
        result = predict(*args,**kwargs)
        if ctrl.in_window and ctrl.response.mix[0]>0:
            offset = (ctrl.response.anchor-ctrl.response.position)[0].numpy()
            anchors.append(ctrl.pending.previous.copy()+offset)
        else:
            anchors.append(None)
        return result
    class Diagnostic(ev.AuditPulse):
        def metrics(self,clean,target):
            info = super().metrics(clean,target)
            if self.start is not None and self.origin is not None:
                end = self.start+self.applied
                hit = next((i for i in range(self.start,min(len(anchors),end)) if anchors[i] is not None),None)
                if hit is not None:
                    info['anchor_drift_mm'] = float(np.linalg.norm(anchors[hit]-self.origin)*1000)
                    if hit>0:
                        info['trigger_drift_mm'] = float(np.linalg.norm(self.tips[hit-1]-self.origin)*1000)
                    if self.applied==self.duration:
                        info['return_to_anchor_s'] = ev.local_recovery(self.tips,anchors[hit],end)
            anchors.clear()
            return info
    with patch.object(ev.env,'_contacts',sample), patch.object(ctrl,'predict',observe), patch.object(ev,'AuditPulse',Diagnostic):
        rows = ev.episodes(ctrl,seed,cases,duration=duration,onset=onset)
    for r in rows:
        r.update(kind=kind, duration=duration, onset=onset, ever_active=any(r['options']))
        for field in ('options','along_force_mm'):
            r.pop(field,None)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--count',type=int,default=12)
    cli.add_argument('--workers',type=int,default=12)
    cli.add_argument('--kinds',nargs='+',choices=['ideal','legacy','candidate','zero'],
                     default=['ideal','legacy','candidate','zero'])
    cli.add_argument('--variable',action='store_true')
    args = cli.parse_args()
    if args.variable:
        rng = np.random.default_rng(121591)
        layouts = [(357000+i,int(rng.integers(1,201)),int(rng.integers(0,66))) for i in range(args.count)]
    else:
        layouts = [(336015,200,51),(336002,200,61)]
        layouts.extend((356000+i,50 if i%2==0 else 200,20) for i in range(args.count))
    jobs = [(args.root,k,*params) for params in layouts for k in args.kinds]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=ev.initialize) as pool:
        with args.output.open('x') as f:
            for rows in pool.map(job,jobs):
                for r in rows:
                    print(json.dumps(r,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()),file=f)
                f.flush()
                print(rows[0]['kind'],rows[0]['seed'],sum(r['success'] for r in rows),
                      [r.get('trigger_ms') for r in rows],flush=True)
