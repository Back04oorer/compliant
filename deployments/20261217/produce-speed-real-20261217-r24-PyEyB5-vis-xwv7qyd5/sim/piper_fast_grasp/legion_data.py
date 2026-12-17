"""Prepare offline records for an observer study, never used by the deployed policy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

# All sessions on 12/15 stay out of model and threshold selection, including the early stop.
def split(bag):
    if bag.startswith("20261215_"):
        return 'test'
    return 'valid' if bag.startswith("20261214_235949_") else 'train'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_next(out):
    import h5py
    groups, sources = {}, {}
    for i, path in enumerate(sorted(Path('runs/nero_next/mit/data').glob('*.h5'))):
        with h5py.File(path) as f:
            if f.attrs['mode'] != 'mit' or int(f.attrs['hz']) != 100:
                raise ValueError(path)
            sources[path.name] = digest(path)
            for key, ep in f.items():
                ticks = ep['joint_pos/timestamps'][:]
                if not np.all(np.diff(ticks) == 10000000):
                    raise ValueError('Non-contiguous recording')
                q, u = (ep[k+'/data'][:].astype(float) for k in ('joint_pos', 'joint_cmd'))
                if not np.array_equal(ticks, ep['joint_cmd/timestamps'][:]):
                    raise ValueError('Timestamps do not match')
                # NEXT uses 20 ms. Recompute a backward 25 ms difference on its 10 ms
                # grid, without crossing an episode boundary. This is only an approximation.
                v = (q[3:]-.5*(q[:-3]+q[1:-2]))/.025
                groups[f'{path.stem}_{key}'] = np.c_[q[3:], v, u[3:]].astype('f')
    np.savez_compressed(out/'next.npz', **groups)
    (out/'next.json').write_text(json.dumps(sources, indent=2)+'\n')
    print(len(groups), 'NEXT clips,', sum(map(len,groups.values())), 'rows')


def trials(path):
    groups = []
    for line in gzip.open(path):
        row = json.loads(line)
        if row['event'] == 'start':
            groups.append((row, []))
        else:
            groups[-1][1].append(row)
    return groups


# Columns for each causal sample: seven angles, seven velocities, acknowledged
# target (only consumed by LATER samples), joint time, acknowledgement, jaw, z.
Q, V, U = slice(0,7), slice(7,14), slice(14,21)
T, ACK, WIDTH, Z = 21, 22, 23, 24


def prepare(out):
    import mujoco
    from .mit_fp_vision import plant
    env = plant()
    env.reset(seed=0)
    data, info = {}, []
    for meta, rows in trials(out/'trials.jsonl.gz'):
        if not rows:
            continue
        def field(k):
            return np.array([r[k] for r in rows])
        name = meta['bag']+'_'+str(meta['trial'])
        if (np.diff(field('action_id')) != 1).any():
            raise ValueError(name)
        z = []
        for row in rows:
            env.data.qpos[env.qa] = row['q']
            mujoco.mj_fwdPosition(env.model, env.data)
            z.append(env.data.site_xpos[env.tip,2]-env.surface)
        joint, ack = field('joint_time'), field('monotonic')
        arr = np.c_[field('q'), field('qd'), field('target')[:,:7], joint-joint[0], ack-joint[0],
                    field('width'), z]
        if not np.isfinite(arr).all() or (np.diff(ack) <= 0).any() or (ack < joint).any():
            raise ValueError(name)
        # Use the contiguous free approach only. Keep the full episode for the legacy diagnostic.
        end = next((j for j,r in enumerate(arr) if r[WIDTH] < .047 or r[Z] < .045), len(arr))
        use = end if end >= 20 else 0
        data[name] = arr[:use]
        info.append(dict(**meta, name=name, split=split(meta['bag']), total=len(arr), approach=use))
    np.savez_compressed(out/'approach.npz', **data)
    results = dict(groups=info, trials_sha256=digest(out/'trials.jsonl.gz'))
    for part in ['train','valid','test']:
        arrs = [data[d['name']] for d in info if d['split']==part and d['approach']]
        dt = np.concatenate([np.diff(a[:,T]) for a in arrs])
        logs = np.concatenate(arrs)
        ms = lambda x: np.round(np.percentile(x,[5,50,95])*1000,3).tolist()
        # Compare backward difference to reported speeds, only using earlier positions.
        errors = {}
        for window in range(15,41):
            residuals = []
            for a in arrs:
                mask = a[:,T] >= .04
                t = a[mask,T]-window/1000
                q0 = np.stack([np.interp(t,a[:,T],q) for q in a[:,Q].T],1)
                residuals.extend(((a[mask,Q]-q0)/(window/1000)-a[mask,V]).tolist())
            errors[window] = float(np.sqrt(np.mean(np.square(residuals))))
        best = min(errors,key=errors.get)
        results[part] = dict(episodes=len(arrs), rows=len(logs), valid10=int((abs(dt-.01)<.001).sum()),
                             intervals=len(dt), joint_ms=ms(dt), ack_age_ms=ms(logs[:,ACK]-logs[:,T]),
                             best_window_ms=best, rmse_rad_s=errors)
        print(part, {k:v for k,v in results[part].items() if k!='rmse_rad_s'}, flush=True)
    (out/'records.json').write_text(json.dumps(results,indent=2)+'\n')


def records(root, part):
    with np.load(root/'approach.npz') as data:
        return {k:data[k] for k in data.files if len(data[k]) and split(k)==part}


def next_records(root, part):
    with np.load(root/'next.npz') as data:
        for k in data.files:
            # The 121443 set was used to fit the original plant, keep 120056 separate.
            if ('test' if '_120056_' in k else 'train') != part:
                continue
            a = data[k]
            t = np.arange(len(a))*.01
            yield k, np.c_[a,t,t,np.full((len(a),2),.08)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('--next', action='store_true')
    a = cli.parse_args()
    (export_next if a.next else prepare)(a.out)
