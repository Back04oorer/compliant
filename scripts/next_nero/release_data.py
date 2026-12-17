"""Offline force histories for a causal release detector at the soft MIT setting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import mujoco as mj
import numpy as np

from .twin import Twin

POSES = Path('outputs/next_mit_release_v2_1/sweep_1000/poses.npz')
OUT = Path('outputs/nero_release_v3_01')
CAL_OUT = Path('outputs/nero_release_v31_01')
STEPS = 512
RAD = np.pi/180000
SOFT = .35
KD = np.array([.8, .8, .8, .7, .5, .4, .3])


def force_history(rng, kind):
    """World frame forces on the gripper. Random durations, signs and directions."""
    force = np.zeros((STEPS, 3))
    if kind == 0:
        return force
    a = rng.integers(50, 132)
    b = rng.integers(a+80, STEPS-45)
    amp = rng.uniform(3, 15)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    lo = rng.uniform(.4, min(amp, 5))
    if kind == 1:
        force[a:b] = amp*direction
    elif kind == 2:
        j = rng.integers(a+20, b-25)
        force[a:j] = amp*direction
        force[j:b] = lo*direction
    elif kind == 3:
        j = rng.integers(a+15, b-30)
        force[a:b] = np.interp(np.arange(a,b), [a,j,b],[0,amp,0])[:,None]*direction
    elif kind == 4:
        y = np.sin(np.arange(b-a)*rng.uniform(.02,.14)+rng.uniform(-3,3))
        force[a:b] = (lo+(amp-lo)*(.5+.5*y))[:,None]*direction
    elif kind == 5:
        force[a:b] = amp*direction*np.sin(np.arange(b-a)[:,None]*rng.uniform(.015,.10))
    elif kind == 6:
        force[a:] = (lo if rng.random()<.5 else amp)*direction
    else:
        t = a
        last = np.zeros(3)
        while t < b:
            if kind == 9 and rng.random() < .5:
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
            level = rng.choice([0.,lo,amp,rng.uniform(.2,12)])
            if kind == 8 and rng.random()<.5:
                level *= -1
            j = min(b, t+rng.integers(1,106))
            target = direction*level
            force[t:j] = np.linspace(last, target, j-t, endpoint=False)
            t = min(b, j+rng.integers(0,97))
            force[j:t] = target
            last = target
    return force


def init():
    global twin, poses, gain, damp, friction
    twin = Twin()
    poses = np.load(POSES)['q']
    m = twin.model
    gain = m.actuator_gainprm[twin.act, 0].copy()
    damp = -m.actuator_biasprm[twin.act, 2].copy()
    friction = m.dof_frictionloss[twin.dof].copy()


def generate(index, calibrated=False):
    rng = np.random.default_rng((83149 if calibrated else 32934) + index)
    # Reserve poses 0:256 for previous benchmarks, 256:384 for final evaluation.
    val = index < 512
    pose = rng.integers(384,480) if val else rng.integers(480,1000)
    cmd = poses[pose]
    kind = index % 12
    force = force_history(rng, kind)
    m = twin.model
    scale = rng.uniform(.92,1.08,7)
    m.actuator_gainprm[twin.act,0] = gain*SOFT*scale
    m.actuator_biasprm[twin.act,1] = -gain*SOFT*scale
    m.actuator_biasprm[twin.act,2] = -damp*np.round(KD*np.sqrt(SOFT),3)/KD*rng.uniform(.92,1.08,7)
    m.dof_frictionloss[twin.dof] = friction*rng.uniform(.85,1.15,7)
    neutral = cmd
    if calibrated:
        # Static offsets in the equilibrium, not extra external-force labels.
        # Scales cover the observed order of magnitude, not an identified friction model.
        spread = [.012,.014,.018,.018,.030,.027,.045]
        offset = np.clip(rng.normal(size=7),-2,2)*spread
        neutral = cmd + offset
        m.dof_frictionloss[twin.dof] = friction*rng.uniform(.65,1.50,7)
    twin.initialize(neutral, np.zeros(7))
    d = twin.states[1]
    d.ctrl[twin.act] = neutral
    mj.mj_step(m,d,nstep=800)
    body = m.body('gripper_base').id
    q = np.empty((STEPS,7))
    tau = np.empty_like(q)
    for j, vec in enumerate(force):
        d.xfrc_applied[body,:3] = vec
        mj.mj_step(m,d,nstep=twin.substeps)
        q[j] = d.qpos[twin.qa]
        tau[j] = (d.qfrc_actuator+d.qfrc_gravcomp)[twin.dof]
    if calibrated:
        q += rng.normal(0,rng.uniform(0,.55*RAD),q.shape)
    q = np.round(q/RAD)*RAD
    tau += rng.normal(0,.05,7)+rng.normal(0,rng.uniform(.012,.065),tau.shape)
    return q, tau, cmd, np.linalg.norm(force,axis=1), pose, kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--count', type=int, default=6144)
    parser.add_argument('--calibrated',action='store_true')
    args = parser.parse_args()
    path = (CAL_OUT if args.calibrated else OUT)/'data'
    path.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for i in range(0,args.count,256):
            dest = path/f'{i:05}.npz'
            if dest.exists():
                continue
            rows = pool.map(generate,range(i,min(i+256,args.count)),repeat(args.calibrated),chunksize=4)
            arrays = dict(zip(('q','tau','cmd','load','pose','kind'),map(np.stack,zip(*rows))))
            assert all(np.isfinite(x).all() for x in arrays.values())
            with dest.with_suffix('.tmp').open('wb') as f:
                np.savez(f, **{k:v.astype('f') if v.dtype.kind=='f' else v for k,v in arrays.items()})
            dest.with_suffix('.tmp').replace(dest)
            print(dest,flush=True)


if __name__ == '__main__':
    main()
