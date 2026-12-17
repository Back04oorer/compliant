"""Offline paired force sweep at spatially distributed recorded poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np
import torch

from .impedance import VERSION
from .impedance_eval import DATA, RUN, Scenario, Twin, inspect_file, load_model, profile, simulate

SEED = 20261216
FORCES = (1, 2, 3, 5, 10, 15, 20, 25, 30)
SIZE = 1000
BATCH = 100


def select(q, xyz, size, rng):
    # Shuffle before deduplication to avoid favoring the first recorded visit.
    ids = rng.permutation(np.flatnonzero(xyz[:, 2] >= .05))
    _, first = np.unique(np.floor(xyz[ids] / .03), axis=0, return_index=True)
    idx = ids[rng.choice(first, size, replace=False)]
    directions = rng.normal(size=(size, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return q[idx], xyz[idx], directions


def sample(twin, poses):
    m, d = twin.model, twin.states[1]
    lo, hi = m.jnt_range[twin.qa].T
    q = np.unique(poses[np.all((poses > lo+.1) & (poses < hi-.1), axis=1)], axis=0)
    twin.initialize(q[0], np.zeros(7))
    xyz = []
    for row in q:
        d.qpos[twin.qa] = row
        mj.mj_fwdPosition(m, d)
        xyz.append(d.site_xpos[twin.tip].copy())
    return select(q, np.array(xyz), SIZE, np.random.default_rng(SEED))


def init_worker(md):
    global twin, loaded
    torch.set_num_threads(1)
    twin = Twin()
    loaded = load_model(RUN, md)


def run_batch(out, first, q, xyz, direction, force, noise=.03):
    # 0.5 s rest, 0.5 s pulse, 5 s recovery. Controls have no release.
    control = force == 0
    f = np.zeros((300 if control else 600, len(q), 3))
    if control:
        f[50:, 1::2] = 30 * direction[1::2]
    else:
        f[50:100] = force * direction
    case = Scenario('sweep', q, f, noise)
    fixed = simulate(twin, case)
    adaptive = simulate(twin, case, loaded, noise_seed=SEED+first)
    lo, hi = twin.model.jnt_range[twin.qa].T
    table = twin.model.geom('grasp_table')
    top = (table.pos[2]+table.size[2])*1000
    data = {}
    for key, trace in [('fixed', fixed), ('adaptive', adaptive)]:
        data[key] = np.linalg.norm(trace['xyz'], axis=2).astype('f')
        data[key+'_limit'] = np.any((trace['q'] < lo) | (trace['q'] > hi), axis=(0, 2))
        data[key+'_low'] = xyz[:, 2]*1000 + trace['xyz'][:, :, 2].min(0) <= top
    name = f'f{force:02}_{first:04}.npz'
    np.savez(out/name, **data, k=adaptive['k'].astype('f'), force=np.linalg.norm(f, axis=2).max(0))
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--quiet-10n', action='store_true',
                        help='Run the same 10 N trials without added motor torque noise')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with h5py.File(DATA) as f:
        md = profile('mit', f.attrs['binding'])
        poses = np.vstack([ep['joint_pos/data'][:] for ep in f.values()]).astype(float)
    inspect_file(DATA, md)
    q, xyz, direction = sample(Twin(), poses)
    np.savez(out/'poses.npz', q=q, xyz=xyz, direction=direction)
    forces, noise = ((10,), 0.) if args.quiet_10n else (FORCES, .03)
    config = dict(controller=VERSION, dataset=str(DATA), model=str(RUN), seed=SEED, batch=BATCH, forces=forces,
                  poses=len(q), noise_nm=noise, mujoco=mj.__version__, torch=torch.__version__)
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print('jaw_center bounds (m)', xyz.min(0), xyz.max(0), flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'),
                             initializer=init_worker, initargs=(md,)) as pool:
        futures = []
        for force in (forces if args.quiet_10n else (*forces, 0)):
            for i in range(0, len(q), BATCH):
                s = slice(i, i+BATCH)
                futures.append(pool.submit(run_batch, out, i, q[s], xyz[s], direction[s], force, noise))
        for i, job in enumerate(as_completed(futures)):
            print(i+1, '/', len(futures), job.result(), flush=True)


if __name__ == '__main__':
    main()
