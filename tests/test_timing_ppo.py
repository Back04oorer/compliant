"""Timing identification, weight-only adaptation and offline audit invariants."""
import runpy
import sys
from pathlib import Path
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def timing():
    for module in ('torch','mujoco','gymnasium','scipy'):
        pytest.importorskip(module)
    from sim.piper_fast_grasp import timing_ppo
    return timing_ppo


def free_travel():
    # Millisecond integration independent of the fitter's vectorized filter.
    dt = 14
    target = np.clip(76-(np.arange(70)-8)*1.7,28,76)
    state = command = 76.
    rows = []
    decay = np.exp(-1/76)
    feedback = [state]
    for t in range(dt*len(target)):
        if t%dt==0:
            i = t//dt
            rows.append(dict(monotonic=t*.001,feedback_time=(t-8)*.001,width_in=feedback[max(0,t-dt)]*.001,
                             target=[0]*7+[target[i]*.001],action=[0,0,int(i>=29)],action_id=i,
                             pose=[0,0,0,1,0,0,0],feedback=dict(joint_stamp=(t-6)*.001)))
        command += np.clip(target[t//dt]-command,-.16,.16)
        state = decay*state+(1-decay)*command
        feedback.append(state)
    return rows


def test_fit_free_travel_and_ignore_contact():
    pytest.importorskip('scipy')
    from sim.piper_fast_grasp.timing_fit import fit
    rows = free_travel()
    data = fit(rows)
    assert (data['tau_ms'],data['delay_ms'])==(76,14)
    assert data['rmse_mm'] < .05 < data['ref_rmse_mm']
    assert data['intervals']==[14]*(len(rows)-1)
    assert data['age']==[8]*len(rows)
    assert data['request_step']==29
    for r in rows[data['free']+1:]:
        r['width_in']=.04
    assert fit(rows)==data
    rows[5]['monotonic']=rows[4]['monotonic']
    with pytest.raises(ValueError,match='timestamps'):
        fit(rows)


def test_weights_are_ordinary_student_parameters(timing,tmp_path):
    t = timing
    from sim.piper_fast_grasp.timing_select import adjust
    w = t.train.parameters(t.p.network())
    original = [a.copy() for a in w]
    x = np.random.default_rng(22).normal(size=(128,12))
    basis = t.directions(w,x,'cpu')
    assert basis.shape==(7,65)
    same = t.perturb(w,basis,np.zeros(21),True,True,True)
    candidate = t.perturb(w,basis,np.ones(21),True,True,True)
    tuned = adjust(candidate,np.ones(10))
    for a,b,c,d,e in zip(original,w,same,candidate,tuned):
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,c)
        assert a.shape==d.shape==e.shape and np.isfinite(e).all()
    assert not np.array_equal(w[-2],candidate[-2])
    source = tmp_path/'source'
    source.write_bytes(b'test')
    out = tmp_path/'candidate.pt'
    t.save(out,candidate,0,source,method='distillation + parameter search')
    payload = t.torch.load(out,map_location='cpu',weights_only=True)
    assert payload['algorithm']=='distillation + parameter search'
    assert payload['source_sha256']==t.train.digest(source)
    back = t.train.parameters(t.train.gaussian(out))
    for ref,actual in zip(candidate,back):
        np.testing.assert_allclose(ref,actual,rtol=1e-6,atol=1e-7)


def test_restart_replays_whole_batch(timing,monkeypatch):
    attempts = []

    class Pool:
        def __init__(self,*a,**kw):
            pass

        def shutdown(self,**kw):
            pass

        def map(self,fn,jobs):
            attempts.append(list(jobs))
            yield fn(jobs[0])
            if len(attempts)==1:
                raise BrokenProcessPool()
            yield from map(fn,jobs[1:])

    monkeypatch.setattr(timing,'ProcessPoolExecutor',Pool)
    pool = timing.Samplers(2)
    assert pool.map(abs,iter([-1,-2,-3]))==[1,2,3]
    assert attempts==[[-1,-2,-3]]*2 and pool.restarts==1
    pool.close()


def test_sweep_crosses_directions_and_magnitudes(monkeypatch,timing):
    # The live controller is only present in the archived no-wait bundle.
    monkeypatch.setitem(sys.modules,'audit',SimpleNamespace(BASE=None,episode=None,live=None))
    script = Path(__file__).resolve().parents[1]/'scripts/topcam_v8/latency_audit.py'
    sweep = runpy.run_path(str(script))['sweep']
    cases = [sweep(j,k,14) for j in range(24) for k in range(6)]
    assert {c[2] for c in cases}=={14,31,50}
    combos = {(axis,force,duration) for axis,force,_,duration in cases}
    assert len(combos)==len(cases)==144
    assert combos=={(axis,s*f,d) for axis in range(3) for s in (-1,1)
                    for f in (2,5,10,14,18,20) for d in (7,36,71,143)}


def test_paired_update_has_no_drift_for_equal_returns(timing):
    t = timing.torch
    e = t.eye(3)
    paired = t.cat([e,-e])
    same = t.arange(3.).repeat(2)
    t.testing.assert_close(timing.update(paired,same),t.zeros(3))
    same[0] += 1.
    shift = timing.update(paired,same)
    assert shift[0]>0 and not shift[1:].any()


def test_displacement_uses_force_sign_with_moving_baseline():
    from scripts.topcam_v8.timing_report import CANDIDATE, displacement, motion
    rows = []
    for seed in range(16):
        for i in range(7):
            force = (0,5,-5,5,-5,5,-5)[i]
            axis = max(0,(i-1)//2)
            end = [10,30,50]
            end[axis] += force
            rows.append(dict(name=CANDIDATE,clock='P',seed=seed,axis='XYZ'[axis],newtons=force,
                             jaw_ms=76,active=1,success=True,steps=2,wait=0,onset=1,duration=1,
                             first_force_ms=14,last_force_ms=28,yielding_ms=14,
                             tip_path=[[14,11,40,60],[28,*end]]))
    report = dict(complete=True,rows=rows)
    values = displacement(motion(report,rows))
    assert values==dict(n=96,median_mm=5,positive=96,positive_active_passed=96)
    rows[1]['tip_path'][0][1] += 1
    with pytest.raises(ValueError,match='before force'):
        motion(report,rows)
