"""Additional unseen, continuously varying forces on a disjoint pose cohort."""
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context

import numpy as np

from . import release_eval as ev
from .release_data import OUT, POSES, SOFT


def irregular(rotate, seed=9365):
    poses = np.load(POSES)
    q, axis = (poses[k][320:384] for k in ('q','direction'))
    rng = np.random.default_rng(seed)
    stop = 590
    t = np.arange(stop-70)
    force = np.zeros((stop+220,len(q),3))
    for i, direction in enumerate(axis):
        knots = np.r_[0,np.sort(rng.choice(np.arange(25,len(t)-25),size=8,replace=False)),len(t)]
        peaks = rng.uniform(6,13,4)
        levels = np.column_stack((peaks,rng.uniform(.6,3.5,4))).ravel()
        amp = np.interp(t,knots,np.r_[0,levels,0])
        if rotate:
            side = np.cross(direction, rng.normal(size=3))
            side /= np.linalg.norm(side)
            angle = 1.9*np.sin(t*rng.uniform(.014,.035))
            direction = np.cos(angle[:,None])*direction+np.sin(angle[:,None])*side
        force[70:stop,i] = amp[:,None]*direction
    return ev.Scenario('rotate' if rotate else 'irregular',q,force,.05),stop


def run(pair):
    variant, rotate = pair
    case,s = irregular(rotate)
    policy = ev.Policy(len(case.q),ev.reference(variant=='trend'),ev.model if variant=='gru' else None)
    r = ev.simulate(ev.twin,case,ev.predictor,noise_seed=1563,gain_policy=policy)
    hard = r['k']>SOFT+1e-6
    load = np.linalg.norm(case.force,axis=2)
    err = np.linalg.norm(r['xyz'][s+199],axis=1)
    np.savez(OUT/f'{variant}_{case.name}.npz',force=case.force,cmd=case.q,k=r['k'],xyz=r['xyz'])
    return dict(case=case.name,variant=variant,early=int((hard & (load>0)).any(0).sum()),
                over1=int((hard & (load>=1)).any(0).sum()),post=int(hard[s:].any(0).sum()),
                median_mm=float(np.median(err)),p95_mm=float(np.percentile(err,95)))


if __name__=='__main__':
    jobs = [(v,r) for v in ('base','trend','gru') for r in (False, True)]
    with ProcessPoolExecutor(6,mp_context=get_context('spawn'),initializer=ev.init) as pool:
        results = list(pool.map(run,jobs))
    print(results)
    (OUT/'stress.json').write_text(json.dumps(results,indent=2)+'\n')
