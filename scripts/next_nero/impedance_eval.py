"""Paired MuJoCo evaluation of NEXT-based impedance recovery, entirely offline."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np
import torch

from .impedance import Recovery, SOFT, VERSION
from .pipeline import inspect_file, load_model, profile
from .stream import HISTORY, RAD
from .twin import DT, Twin

ROOT = Path('runs/nero_next/mit')
DATA = ROOT/'data/20261214_121443_786249.h5'
RUN = ROOT/'models/20261214_123312_171086/nero_single_20261214_123321'
KD = np.array([.8, .8, .8, .7, .5, .4, .3])


class Predictor:
    """Batched equivalent of Monitor.update with independent 50-sample histories."""

    def __init__(self, loaded, size):
        self.loaded = loaded
        self.rows = np.zeros((size, HISTORY, 21), np.float32)
        self.count = 0

    @torch.inference_mode()
    def update(self, q, v, cmd, motor):
        self.rows[:, :-1] = self.rows[:, 1:].copy()
        q = q.astype(np.float32)
        self.rows[:, -1] = np.concatenate((q, v, cmd.astype(np.float32)-q), axis=1)
        self.count += 1
        if self.count < HISTORY:
            return None
        n = self.loaded.normalization
        x = (self.rows-n['x_mean'])/n['x_std']
        pred = self.loaded.model(torch.from_numpy(x)).numpy()
        return motor - (pred*n['y_std']+n['y_mean'])


@dataclass
class Scenario:
    name: str
    q: np.ndarray
    force: np.ndarray  # tick, trial, XYZ. Only physics and scoring see this.
    noise: float = 0.


def scenarios(poses, extra):
    # First cohort reproduces the original 12 poses x six signed world axes.
    ids = np.linspace(0, len(poses)-1, 12, dtype=int)
    q = np.repeat(poses[ids], 6, axis=0)
    axes = np.tile(np.vstack((np.eye(3), -np.eye(3))), (12, 1))
    pulse = np.zeros((300, len(q), 3))
    pulse[50:100] = 10*axes
    # Include the end of the temporary boost and another ~2 s at soft gains.
    yield Scenario('axis10', q, np.pad(pulse, ((0, 300), (0, 0), (0, 0))))
    if not extra:
        return
    yield Scenario('axis5', q, pulse*.5)
    rng = np.random.default_rng(20261215)
    q = poses[rng.choice(np.setdiff1d(np.arange(len(poses)), ids), 72, replace=False)]
    axes = rng.normal(size=q.shape[:1]+(3,))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    pulse = np.zeros((350, len(q), 3))
    for i, direction in enumerate(axes):
        start = rng.integers(20, 60)
        pulse[start:start+rng.integers(20, 91), i] = direction*rng.uniform(5, 12)
    yield Scenario('diagonal', q, pulse, .03)
    # No release in this control group, and no force at all in the first half.
    hold = np.zeros((300, len(q), 3))
    hold[50:, 36:] = axes[36:]*10
    yield Scenario('control', q, hold, .03)
    twice = np.zeros((400, len(q), 3))
    twice[30:80] = twice[115:180] = axes*10
    yield Scenario('repeat', q, twice, .03)
    # Gradually reduced force can resemble release while still loaded.
    taper = np.zeros((350, len(q), 3))
    taper[30:80] = axes*10
    taper[80:140] = np.linspace(10, 0, 60, endpoint=False)[:, None, None]*axes
    yield Scenario('taper', q, taper, .03)
    slow = np.zeros((410, len(q), 3))
    slow[30:80] = axes*10
    slow[80:200] = np.linspace(10, 0, 120, endpoint=False)[:, None, None]*axes
    yield Scenario('slow', q, slow, .03)
    partial = np.zeros((400, len(q), 3))
    partial[30:80] = axes*10
    partial[80:190] = axes*5
    yield Scenario('partial', q, partial, .03)
    # A separate set of directions and poses for lighter remaining loads.
    axes = rng.normal(size=(72, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    q = poses[rng.choice(np.setdiff1d(np.arange(len(poses)), ids), 72, replace=False)]
    lighter = np.zeros_like(partial)
    lighter[30:80] = axes*10
    lighter[80:190] = axes*3
    yield Scenario('partial3', q, lighter, .03)
    late = np.zeros((440, len(q), 3))
    late[30:80] = late[160:230] = axes*10
    yield Scenario('late', q, late, .03)


def repush_scenarios(poses):
    # Same first push as axis10, with noise. Push again 4 s after release,
    # after a full recovery should have returned to the soft setting.
    base = next(scenarios(poses, False))
    initial = base.force[50]
    for name, second in [('same', initial), ('reverse', -initial), ('side', np.roll(initial, 1, axis=1))]:
        f = np.zeros((1050, len(initial), 3))
        f[50:100] = initial
        f[500:550] = second
        yield Scenario('repush_'+name, base.q, f, .03)


def simulate(twin, case, loaded=None, observe=50, noise_seed=72, *, gain_policy=None, assist_nm=None, paired_noise=False):
    """Each MjData is separate. Set gains before every integration on the shared model."""
    m = twin.model
    kp, kv = m.actuator_gainprm[twin.act, 0].copy(), -m.actuator_biasprm[twin.act, 2].copy()
    def gains(k):
        m.actuator_gainprm[twin.act, 0] = kp*k
        m.actuator_biasprm[twin.act, 1] = -kp*k
        m.actuator_biasprm[twin.act, 2] = -kv*np.round(KD*np.sqrt(k), 3)/KD

    cmd = case.q
    n = len(cmd)
    states = []
    gains(SOFT)
    for q in cmd:
        twin.initialize(q, np.zeros(7))
        d = mj.MjData(m)
        d.qpos[:] = twin.states[1].qpos
        d.ctrl[:] = twin.states[1].ctrl
        d.ctrl[twin.act] = q
        mj.mj_step(m, d, nstep=300)
        states.append(d)
    start = np.stack([d.site_xpos[twin.tip] for d in states])
    body = m.body('gripper_base').id
    control = [Recovery(observe) for _ in states]
    predict = Predictor(loaded, n) if loaded is not None else None
    rng = np.random.default_rng(noise_seed)
    ratio = np.full(n, SOFT)
    past = [cmd.copy(), cmd.copy()]
    trace = []
    # Stationary pre-roll. All NEXT windows are full before the first scored tick.
    for i in range(-HISTORY, len(case.force)):
        for j, d in enumerate(states):
            if predict:
                gains(ratio[j])
            if assist_nm is not None:
                d.qfrc_applied[twin.dof] = assist_nm[j]
            d.xfrc_applied[body, :3] = case.force[i, j] if i >= 0 else 0.
            mj.mj_step(m, d, nstep=twin.substeps)
        q = np.stack([d.qpos[twin.qa] for d in states])
        xyz = np.stack([d.site_xpos[twin.tip] for d in states])
        residual = np.zeros((n, 7))
        applied = ratio.copy()
        if predict:
            # Proxy motor measurement. Never inject the true external force into NEXT.
            motor = np.stack([(d.qfrc_actuator+d.qfrc_gravcomp)[twin.dof] for d in states])
            sensed = np.round(q/RAD)*RAD
            if case.noise:
                if paired_noise:
                    motor += np.tile(rng.normal(scale=case.noise, size=(n//2,7)), (2,1))
                else:
                    motor += rng.normal(scale=case.noise, size=motor.shape)
            vel = (sensed-past.pop(0))/(2*DT)
            past.append(sensed)
            residual = predict.update(sensed, vel, cmd, motor)
            if residual is not None:
                if not np.isfinite(residual).all():
                    raise ValueError('Non-finite NEXT estimate')
                if gain_policy is None:
                    ratio = np.array([c.update(*args) for c, args in zip(control, zip(sensed, cmd, residual))])
                else:
                    # The controller sees only measurements, never the force schedule.
                    ratio = gain_policy(sensed, cmd, motor, residual)
        if i >= 0:
            trace.append(np.column_stack((q, (xyz-start)*1000, applied, residual)))
    gains(1.)
    data = np.array(trace)
    if not np.isfinite(data).all():
        raise ValueError('Non-finite simulation state')
    return dict(q=data[:, :, :7], xyz=data[:, :, 7:10], k=data[:, :, 10], residual=data[:, :, 11:])


def score(case, fixed, adaptive):
    on = np.linalg.norm(case.force, axis=2) > 0
    hard = adaptive['k'] > SOFT + 1e-6
    result = dict(trials=len(case.q), no_push=int((~on.any(0)).sum()),
                  false_trigger=int((hard.any(0) & ~on.any(0)).sum()),
                  stiff_under_force=int((hard & on).any(0).sum()))
    if case.name in ('repeat', 'late'):
        second = slice(115, 180) if case.name == 'repeat' else slice(160, 230)
        overlap = hard[second].sum(0)*10
        result.update(second_overlap_ms=float(np.median(overlap)), second_over_200ms=int((overlap>200).sum()))
    if case.name == 'control':
        return result
    stop = len(on)-np.argmax(on[::-1], axis=0)
    j = np.arange(len(stop))
    after = np.arange(len(on))[:, None] >= stop
    rises = hard & ~np.vstack((np.zeros_like(hard[:1]), hard[:-1]))
    hit = rises & after
    if case.name.startswith('repush_'):
        first = rises[100:500].sum(0)
        second = hit.sum(0)
        result.update(first_started=int((first > 0).sum()),
                      once_each=int(((first == 1) & (second == 1)).sum()),
                      extra_ramps=int(((first > 1) | (second > 1)).sum()),
                      hard_before_repush=int(hard[499].sum()), hard_at_end=int(hard[-1].sum()))
    delay = np.argmax(hit, axis=0)-stop
    result.update(ramp_started=int(hit.any(0).sum()),
                  median_ramp_delay_ms=float(np.median(delay[hit.any(0)])*10) if hit.any() else None)
    for key, trace in [('fixed', fixed), ('adaptive', adaptive)]:
        dist = np.linalg.norm(trace['xyz'], axis=2)
        err = dist[stop+199, j]
        result[key] = dict(peak_mm=float(np.median(np.max(dist, axis=0))),
                           error2_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)))
        if case.name == 'axis10':
            result[key].update(error5_mm=float(np.median(dist[stop+499, j])),
                               soft_at_5s=int((trace['k'][stop+499, j] == SOFT).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extra', action='store_true')
    mode.add_argument('--repush', action='store_true', help='Two separate 10 N pushes, 4 s apart')
    parser.add_argument('--observe-ms', type=int, default=500, choices=(0, 500))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    twin = Twin()
    with h5py.File(DATA) as f:
        md = profile('mit', f.attrs['binding'])
        poses = np.vstack([f[f'ep_{i:04}/joint_pos/data'][:] for i in (9, 10, 21, 22)])
    inspect_file(DATA, md)
    loaded = load_model(RUN, md)
    low, high = twin.model.jnt_range[twin.qa].T
    poses = poses[np.all((poses > low+.1) & (poses < high-.1), axis=1)].astype(float)
    (args.out/'config.json').write_text(json.dumps(dict(
        controller=VERSION, observe_ms=args.observe_ms, dataset=str(DATA), run=str(RUN), mujoco=mj.__version__,
        torch=torch.__version__, extra=args.extra, repush=args.repush, seed=20261215), indent=2)+'\n')
    results = {}
    for case in (repush_scenarios(poses) if args.repush else scenarios(poses, args.extra)):
        fixed = simulate(twin, case)
        adaptive = simulate(twin, case, loaded, args.observe_ms//10)
        results[case.name] = score(case, fixed, adaptive)
        print(case.name, results[case.name], flush=True)
        np.savez_compressed(args.out/(case.name+'.npz'), force=case.force, cmd=case.q,
                            **{f'{k}_{field}': val for k, tr in [('fixed', fixed), ('adaptive', adaptive)]
                               for field, val in tr.items()})
        (args.out/'results.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
