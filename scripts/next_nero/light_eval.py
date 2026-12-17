"""Paired V3.1 / V3.2 experiments. Only the simulator applies joint torques."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import numpy as np
import torch
from .release_cal_eval import ev, CAL_OUT, CalibratedStream, POSES
from .light_assist import LocalAssist, PERIOD_NS, RAD

OUT = CAL_OUT.parent/'nero_release_v32_02'
CASES = dict(none=[(0,0),(450,0)], light=[(0,0),(19,2),(59,2),(79,0)],
             mid=[(0,0),(19,5),(59,5),(79,0)], high=[(0,0),(19,10),(59,10),(79,0)],
             sustained=[(0,0),(25,2),(345,2),(395,0)],
             repeat=[(0,0),(20,2),(65,2),(80,0),(160,0),(175,5),(220,5),(235,0)],
             reverse=[(0,0),(35,3),(100,-3),(185,4),(260,-5),(320,0)])

def run(pair):
    name, stress = pair
    n = 64
    with np.load(POSES) as bank:
        q,u = (np.tile(bank[k][256:256+n],(2,1)) for k in ('q','direction'))
    t,y = np.array(CASES[name]).T
    stop = 70+t[-1]
    w = np.zeros(stop+250)
    w[70:stop] = np.interp(np.arange(t[-1]),t,y)
    case = ev.Scenario(name,q,w[:,None,None]*u[None],.03)
    policy = ev.Policy(2*n,ev.recovery)
    for controller in policy.controllers[n:]:
        controller.observe = 100
    policy.stream = CalibratedStream(ev.model)
    assist = LocalAssist(n)
    rng = np.random.default_rng(971)
    tau = np.zeros_like(q)
    trace = []
    def gains(pos,cmd,motor,residual):
        k = policy(pos,cmd,motor,residual)
        if policy.stream.neutral is not None:
            observed = pos[n:] + (rng.integers(-2,3,(n,7))*RAD if stress else 0.)
            value = assist.update(len(trace)*PERIOD_NS,observed,k[n:]<=.35)
            tau[n:] = value
        trace.append(tau[n:].copy())
        return k
    m,axes = ev.twin.model,ev.twin.dof
    fit = m.dof_frictionloss[axes].copy()
    if stress:
        m.dof_frictionloss[axes] *= .65
    try:
        data = ev.simulate(ev.twin,case,ev.predictor,noise_seed=570,gain_policy=gains,
                           assist_nm=tau,paired_noise=True)
    finally:
        m.dof_frictionloss[axes] = fit
    tau_trace = np.array(trace)[-len(w):]
    dist = np.linalg.norm(data['xyz'],axis=2)
    hard = data['k']>.350001
    lo,hi = m.jnt_range[ev.twin.qa].T
    rows=[]
    for j in [slice(0,n),slice(n,2*n)]:
        err = dist[stop+199,j]
        rows.append(dict(peak=np.median(dist[:stop,j].max(0)),err2=np.median(err),
            p95=np.percentile(err,95),max_mm=dist[:,j].max(),
            drift=np.max(np.linalg.norm(np.ptp(data['xyz'][-30:,j],axis=0),axis=1)),
            overlap=int(hard[w!=0,j].any(0).sum()),
            outside=int(((data['q'][:,j]<lo)|(data['q'][:,j]>hi)).any(axis=(0,2)).sum())))
    np.savez_compressed(OUT/f'{name}_{stress}.npz',w=w,tau=tau_trace,**data)
    row=dict(name=name,stress=stress,base=rows[0],assist=rows[1],
             tau_max=np.abs(tau_trace).max(),tail_tau=np.abs(tau_trace[-50:]).max())
    print(json.dumps(row),flush=True)
    return row

def init():
    ev.init()
    ev.model.load_state_dict(torch.load(CAL_OUT/'best.pt',map_location='cpu',weights_only=True)['model'])

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7,mp_context=get_context('spawn'),initializer=init) as pool:
        rows=list(pool.map(run,[(name,s) for s in (False,True) for name in CASES]))
    (OUT/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
