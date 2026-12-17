"""Fit effective command-to-observation lag from archived free jaw motion."""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path('outputs/pose_student/timing_10')
ARCHIVE = Path('outputs/legion_live_08_20261215/jaw_trials.jsonl.gz')


def records():
    with gzip.open(ARCHIVE) as f:
        selected = []
        for line in f:
            group,name,r = json.loads(line)
            if r['event']=='mit_started':
                selected = []
            elif r['event']=='target_accepted':
                selected.append(r)
            elif r['event']=='mit_confirmed' and selected:
                yield group,name,selected,r['reason']
                selected = []


def fit(rows):
    # Effective fit on the policy clock. Delays include read, write and stale
    # feedback. Do not add measured feedback age to the resulting model again.
    if len(rows)<10:
        raise ValueError('Insufficient free-travel measurements')
    t = np.array([r['monotonic'] for r in rows])
    age = 1000*(t-np.array([r['feedback_time'] for r in rows]))
    t = (t-t[0])*1000
    dt = np.diff(t)
    actual = np.array([r['width_in'] for r in rows])*1000
    target = np.array([r['target'][7] for r in rows])*1000
    if np.any(dt<=0) or not np.isfinite([t,age,actual,target]).all():
        raise ValueError('Expected finite feedback and increasing timestamps')
    stop = next((i for i,x in enumerate(actual) if x <= 43),len(rows))
    if stop < 10:
        raise ValueError('Insufficient free-travel measurements')
    clock = np.arange(int(t[stop-1])+2)
    cmd = target[np.searchsorted(t,clock,side='right')-1]
    slew = np.empty_like(cmd)
    slew[0] = actual[0]
    for i in range(1,len(cmd)):
        slew[i] = slew[i-1] + np.clip(cmd[i-1]-slew[i-1],-.16,.16)
    delays = np.arange(0,81,2)
    times = t[None,:stop]-delays[:,None]
    grid = []
    for tau in range(20,181,2):
        a = np.exp(-1./tau)
        filtered = lfilter([1-a], [1.,-a],slew,zi=[a*actual[0]])[0]
        pred = np.interp(times,clock,filtered)
        grid.extend((float(err),tau,int(delay)) for err,delay in zip(
            np.sqrt(np.mean((pred-actual[:stop])**2,axis=1)),delays))
    rmse,tau,delay = min(grid)
    ref = min(grid,key=lambda x: abs(x[1]-78)+abs(x[2]-2*float(dt.mean())))
    # Fit uncertainty in the dead time and time constant is correlated.
    near = [x[1]+x[2] for x in grid if x[0] < rmse+.1]
    rise = next((i for i,r in enumerate(rows) if r['action'][2]>0 and actual[i]<60),None)
    if rise is None:
        raise ValueError('No lift request during closure')
    return dict(accepted=len(rows),free=stop,rate_hz=round(1000/float(dt.mean()),1),
                dt_ms=np.percentile(dt,[10,50,90]).round(2).tolist(),
                age_ms=np.percentile(age,[10,50,90]).round(2).tolist(),
                tau_ms=tau,delay_ms=delay,rmse_mm=round(rmse,3),ref_rmse_mm=round(ref[0],3),
                combined_range_ms=[min(near),max(near)],width_at_request_mm=round(float(actual[rise]),3),
                request_step=rows[rise]['action_id'],pose=rows[0]['pose'],
                intervals=np.diff(np.rint(t).astype(int)).tolist(),
                age=[round((r['monotonic']-r['feedback']['joint_stamp'])*1000)+2 for r in rows])


if __name__=='__main__':
    results=[]
    for g,n,rows,reason in records():
        data = fit(rows)
        results.append(dict(group=g,bag=n,reason=reason,**data))
        print(g,n,*[data[k] for k in ('rate_hz','tau_ms','delay_ms','rmse_mm','ref_rmse_mm',
                                        'combined_range_ms','width_at_request_mm')])
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'fit.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
