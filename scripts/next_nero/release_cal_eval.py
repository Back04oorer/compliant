"""V3.1 paired simulation. Calibrate only on 50 known unloaded pre-roll samples."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch

from . import release_eval as ev
from .release_data import CAL_OUT, POSES, SOFT
from .release_stress import irregular


class CalibratedStream(ev.Stream):
    def __init__(self, model):
        super().__init__(model)
        self.prefix = []
        self.neutral = None

    def update(self, q, cmd, motor):
        if self.neutral is None:
            self.prefix.append((q.copy(),motor.copy()))
            if len(self.prefix)==50:
                self.neutral, self.initial = np.median(self.prefix,axis=0)
            return np.ones(len(q))
        # Shift only the input of the GRU. Preserve absolute target, NEXT, plant and controller.
        return super().update(q-self.neutral+cmd, cmd, motor)


def run(idx):
    if idx<9:
        name, points = list(ev.waves())[idx]
        bank = np.load(POSES)
        q, u = (bank[k][256:320] for k in ('q','direction'))
        t,y = np.array(points).T
        stop = int(t[-1])+int(y[-1]!=0)+70
        w = np.zeros(stop+220)
        w[70:stop] = np.interp(np.arange(stop-70),t,y)
        case = ev.Scenario(name,q,w[:,None,None]*u[None],.03)
        seed = 314+256+idx
    else:
        case, stop = irregular(idx==10)
        seed = 1563
    ev.model.load_state_dict(torch.load(CAL_OUT/'best.pt',map_location='cpu',weights_only=True)['model'])
    policy = ev.Policy(len(case.q),ev.recovery)
    policy.stream = CalibratedStream(ev.model)
    data = ev.simulate(ev.twin,case,ev.predictor,noise_seed=seed,gain_policy=policy)
    hard = data['k']>SOFT+1e-6
    rise = hard & ~np.vstack([np.zeros_like(hard[:1]),hard[:-1]])
    force = np.linalg.norm(case.force,axis=2)
    err = np.linalg.norm(data['xyz'][stop+199],axis=1)
    lo, hi = ev.twin.model.jnt_range[ev.twin.qa].T
    np.savez(CAL_OUT/f'{case.name}.npz',k=data['k'],force=force,stop=stop,err=err,
             score=np.asarray(policy.probs)[-len(force):])
    return dict(name=case.name,early=int((rise & (force>0)).any(0).sum()),
                overlap=int((hard & (force>0)).any(0).sum()),
                over1=int((hard & (force>=1)).any(0).sum()),
                post=int(hard[stop:].any(0).sum()),any_ramp=int(hard.any(0).sum()),
                outside=int(((data['q']<lo)|(data['q']>hi)).any(axis=(0,2)).sum()),
                median_mm=float(np.median(err)),p95_mm=float(np.percentile(err,95)))


if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(7,mp_context=get_context('spawn'),initializer=ev.init) as pool:
        jobs=[pool.submit(run,i) for i in [4,2,6,9,10,5,1,0,3,7,8]]
        for job in as_completed(jobs):
            rows.append(job.result())
            print(rows[-1],flush=True)
    (CAL_OUT/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
