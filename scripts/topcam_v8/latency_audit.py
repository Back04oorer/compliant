"""Offline A/B, executed from the no-wait Legion bundle with simulated RPC."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from audit import BASE, episode, live
from sim.piper_fast_grasp.mit_student import digest


def sweep(j, k, tick):
    """Each block of six layouts crosses all six directions and force levels."""
    magnitude = (2,5,10,14,18,20)[(j+k)%6]
    onset = (200,440,700)[(j//2+k)%3]
    duration = (100,500,1000,2000)[j//6]
    return k//2, magnitude*(-1 if k%2 else 1), round(onset/tick), round(duration/tick)


def run(job):
    root, name, candidate, row, profile, axis, force, onset, duration, track_tip = job
    dt,tau,delay,lag,*trace = profile
    cadence = trace[0] if trace else None
    result = dict(seed=row['seed'],measured=False,success=False,active=0,wait=0,axis='XYZ'[axis],
                  newtons=force,jaw_ms=tau,tick_ms=dt,width_at_rise_mm=None)
    if 'estimate' in row:
        trace = [] if track_tip else None
        result = episode(root,row['seed'],axis,force,duration,onset,dt,tau,candidate=candidate,
                         registration=row,delay=delay,camera_lag=lag,verify=True,cadence=cadence,trace=trace)
        if trace is not None:
            result['tip_path'] = [[r['ms'],*r['xyz_mm']] for r in trace]
    else:
        result.update(result=row['failure'])
    assert not result['wait']
    return dict(name=name,clock=cadence['bag'] if cadence else 'constant',**result)


def main(args):
    if 'grip_wait' in Path(live.__file__).read_text().lower():
        raise ValueError('Use the v3 no-wait package')
    torch.set_num_threads(1)
    cache = json.loads(args.poses.read_text())
    assert cache['centered'] and cache['wide']
    cases = cache['records'][:args.count]
    choices = [(path.parent.name+'/'+path.stem,path) for path in args.models]
    if not args.skip_base:
        choices.insert(0,('base',None))
    jobs = []
    clocks = [r for r in json.loads(args.timing.read_text()) if r['group']=='P'] if args.timing else []
    if args.timing and len(clocks)!=2:
        raise ValueError('Expected the two recorded P timings')
    if args.only_timing and not clocks:
        raise ValueError('Clock log required')
    if len(cases)!=args.count or len(set(row['seed'] for row in cases))!=args.count:
        raise ValueError('Expected the requested number of distinct registrations')
    if args.mode=='sweep' and (not clocks or len(cases)!=24):
        raise ValueError('The force sweep requires --timing and --count 24')
    for j,row in enumerate(cases):
        fitted = []
        if clocks:
            trace = clocks[j%len(clocks)]
            fitted = [(14,trace['tau_ms'],round(trace['delay_ms']/14),80,trace)]
        regular = [] if args.only_timing else [(10,78,2,80),(14,110,2,90),(14,140,2,90)]
        for name,path in choices:
            if args.mode=='sweep':
                for k in range(6):
                    jobs.append((args.root,name,path,row,fitted[0],*sweep(j,k,fitted[0][0])))
                continue
            if args.mode != 'push':
                for profile in regular+fitted:
                    jobs.append((args.root,name,path,row,profile,0,0,20,0))
            if args.mode != 'clean':
                for k in range(6):
                    # Balanced signs and axes, two timings and two magnitudes.
                    force = (5 if (j//2)%2==0 else 10)*(-1 if k%2 else 1)
                    for profile in ([] if args.only_timing else [(10,78,2,80),(14,140,2,80)])+fitted:
                        dt=profile[0]
                        onset = round((200 if (j//4)%2==0 else 440)/dt)
                        jobs.append((args.root,name,path,row,profile,k//2,force,onset,round(200/dt)))
    report = dict(cache=digest(args.poses),models={n:digest(path or BASE) for n,path in choices},
                  bundle=str(Path(live.__file__).resolve()),timing=digest(args.timing) if clocks else None,rows=[])
    # A dead native worker can strand an imap iterator forever. Only remove
    # finished job indices, preserving the exact cases on a bounded retry.
    pending = dict(enumerate(jobs))
    report.update(restarts=0,expected=len(jobs),complete=False)
    while pending:
        try:
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork")) as pool:
                futures = {pool.submit(run,(*job,args.tip_path)):idx for idx,job in pending.items()}
                for f in as_completed(futures):
                    report['rows'].append(f.result())
                    del pending[futures[f]]
                    if len(report['rows'])%32==0:
                        print(len(report['rows']),len(jobs),flush=True)
                        args.out.write_text(json.dumps(report,ensure_ascii=False))
        except BrokenProcessPool:
            if report['restarts']>=4:
                raise
            report['restarts']+=1
            print("Replaying unfinished trials",len(pending),flush=True)
    assert len(report['rows'])==len(jobs)
    report['complete'] = True
    args.out.write_text(json.dumps(report,ensure_ascii=False))
    for name,_ in choices:
        for tau in sorted({r['jaw_ms'] for r in report['rows']}):
            for pushed in [False,True]:
                rows=[r for r in report['rows'] if r['name']==name and r['jaw_ms']==tau and bool(r['newtons'])==pushed]
                if rows:
                    widths = [r['width_at_rise_mm'] for r in rows if r['width_at_rise_mm'] is not None]
                    print(name,tau,'push' if pushed else 'clean',len(rows),
                          'passed/measured/trigger',sum(r['success'] for r in rows),sum(r['measured'] for r in rows),
                          sum(r['active']>0 for r in rows),'opening',round(float(np.median(widths)),2) if widths else None,
                          Counter(r['result'] for r in rows if not r['success']).most_common(3))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('poses',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('models',nargs='+',type=Path)
    cli.add_argument('--skip-base',action='store_true')
    cli.add_argument('--timing',type=Path,help='Timing-only replay from timing_fit')
    cli.add_argument('--only-timing',action='store_true')
    cli.add_argument('--tip-path',action='store_true',help='Record simulated tip XYZ at the policy clock')
    cli.add_argument('--count',type=int,default=16)
    cli.add_argument('--mode',choices=('clean','push','both','sweep'),default='clean')
    cli.add_argument('--workers',type=int,default=16)
    main(cli.parse_args())
