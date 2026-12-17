"""Identify an effective time shift against ACK timestamps using only training approaches."""
from pathlib import Path
import argparse
import json

import mujoco
import numpy as np

from .legion_data import ACK, Q, T, U, V, WIDTH, records
from .mit_fp_vision import plant


def unforced(e, a, shift, window, full=False):
    # Forward replay with the identified MIT gain/armature and no cube near the arm.
    d = e.data
    mujoco.mj_resetData(e.model, d)
    d.joint('box_free').qpos[:3] = [2.,2.,1.]
    d.qpos[e.qa] = d.ctrl[e.arm] = a[0,Q]
    d.qvel[e.dofs] = a[0,V]
    d.qpos[e.fingers] = d.ctrl[e.jaws] = [.5*a[0,WIDTH],-.5*a[0,WIDTH]]
    t = np.rint(1000*a[:,T]).astype(int)
    sync = np.where(a[:,ACK] > a[:,T],shift,0.)
    cmd = np.maximum.accumulate(np.maximum(t, np.rint(a[:,ACK]*1000+sync).astype(int)))
    times = np.unique(np.r_[0,t,np.maximum(0,t-window),cmd])
    q = []
    prev = 0
    for j in times:
        if j > prev:
            mujoco.mj_step(e.model, d, nstep=int(j-prev))
        q.append(d.qpos[e.qa].copy())
        k = np.searchsorted(cmd,j,'right')-1
        if k >= 0:
            d.ctrl[e.arm] = a[k,U]
        prev = j
    pos = np.asarray(q)[np.searchsorted(times,t)]
    v = (pos-np.asarray(q)[np.searchsorted(times,np.maximum(0,t-window))])*(1000/window)
    v += np.maximum(window-t,0)[:,None]/window*a[0,V]
    if full:
        return np.c_[a[:,:23],a[:,Q]-pos,a[:,V]-v]
    return np.c_[pos-a[:,Q], v-a[:,V]][t>=window]


def add_reference(root):
    from .legion_data import next_records
    e = plant()
    e.delayed_gripper()
    e.reset(seed=0)
    cfg = json.loads((root/'alignment.json').read_text())
    for part in ('train','valid','test'):
        seq = {**records(root,part), **dict(next_records(root,part))}
        output = {k:unforced(e,a,cfg['shift_ms'],cfg['window_ms'],True) for k,a in seq.items()}
        np.savez_compressed(root/f'ref_{part}.npz',**output)
        print(part,len(output),flush=True)


def report(root):
    e = plant()
    e.delayed_gripper()
    e.reset(seed=0)
    window = json.loads((root/'records.json').read_text())['train']['best_window_ms']
    train = list(records(root,'train').values())
    def score(data, shift):
        err = np.concatenate([unforced(e,a,shift,window) for a in data])
        return dict(q_rmse_rad=float(np.mean(err[:,Q]**2)**.5), v_rmse_rad_s=float(np.mean(err[:,V]**2)**.5))
    grid = {ms:score(train, ms) for ms in range(-10,11,2)}
    shift = min(grid,key=lambda ms:grid[ms]['v_rmse_rad_s'])
    # This is an effective model alignment, not an independently measured hardware latency.
    settings = dict(window_ms=window, shift_ms=shift, train=grid)
    print('velocity RMSE by shift relative to ACK', {k:round(v['v_rmse_rad_s'],4) for k,v in grid.items()})
    for part in ('valid','test'):
        seq = list(records(root,part).values())
        settings[part] = dict(raw=score(seq,0), calibrated=score(seq,shift))
        print(part, settings[part])
    (root/'alignment.json').write_text(json.dumps(settings,indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--reference',action='store_true')
    args = cli.parse_args()
    (add_reference if args.reference else report)(args.root)
