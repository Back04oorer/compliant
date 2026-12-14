"""Offline MuJoCo identification from NEXT free-motion recordings.

Run with python -m sim.piper_fast_grasp.next_sysid RECORD.h5 OUTPUT_DIR.
Requires h5py and mujoco[sysid] 4.1. The fitted values are simulation-only.
No ROS, device access or live control. Input positions are radians. Metrics are labelled by unit.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

import h5py
import mujoco as mj
from mujoco import rollout, sysid
import numpy as np

from .model import ARM_KD, ARM_KP, D435_CUBE, URDF, build_model

DT = .01
JAW = .038
TRAIN = (0, 1, 2, 3)
TEST = (4, 5, 6, 7)
MIT_KP = np.array([8., 8., 8., 8., 6., 5., 3.])
MIT_KD = np.array([.8, .8, .8, .7, .5, .4, .3])
FIELDS = ('joint_pos', 'joint_vel', 'joint_cmd', 'motor_current_a', 'measured_joint_torque')


@dataclass
class Episode:
    name: str
    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    u: np.ndarray


def read_h5(path):
    episodes = []
    with h5py.File(path) as f:
        if not (f.attrs['complete'] and f.attrs['mode'] == 'mit' and
                f.attrs.get('session_name') == 'free_motion' and
                f.attrs['hz'] == 100 and f.attrs['nero_schema'] == 'nero_v112_next_100hz_v1'):
            raise ValueError("Expected a complete 100 Hz NEXT MIT free_motion recording")
        for name in sorted(f):
            g = f[name]
            t = g['joint_pos/timestamps'][:]
            if t.ndim != 1 or len(t) < 50 or not np.all(np.diff(t) == 10_000_000):
                raise ValueError(f"Noncontiguous segment {name}")
            arrays = []
            for key in FIELDS:
                a = g[key]['data'][:].astype(float)
                if (a.shape != (len(t), 7) or not np.isfinite(a).all() or
                        not np.array_equal(t, g[key]['timestamps'][:])):
                    raise ValueError(f"Invalid {name}/{key}")
                arrays.append(a)
            q, v, u, amps, torque = arrays
            np.testing.assert_allclose(amps * f.attrs['gain'], torque, atol=1e-5)
            np.testing.assert_allclose((q[2:] - q[:-2]) / (2 * DT), v[2:], atol=2e-5)
            if episodes and t[0] <= episodes[-1].t[-1]:
                raise ValueError("Segment time overlap")
            episodes.append(Episode(name, t, q, v, u))
    if not episodes:
        raise ValueError("No episodes in recording")
    return episodes


def nominal(kp, kd):
    return dict(kp=np.array(kp, float), kv=np.array(kd, float),
                armature=np.full(7, .015), frictionloss=np.zeros(7), delay_ms=0.)


def decode(x, fit_j1=False):
    # The original eight-episode protocol keeps J1 at the teleop preset.
    p = nominal(MIT_KP, MIT_KD)
    start = 0 if fit_j1 else 1
    for key, block in zip(('kp', 'kv', 'armature', 'frictionloss'),
                          np.reshape(x[:-1], (4, 7-start))):
        p[key][start:] = np.exp(block)
    p['delay_ms'] = float(x[-1])
    return p


def parameters(fit_j1=False):
    # Use log space so the regularizer penalizes ratios rather than units.
    params = sysid.ParameterDict()
    n = 7 if fit_j1 else 6
    for name, init, lo, hi in [
            ('kp', [105, 100, 50, 80, 25, 25, 18], 1., 450.),
            ('kv', [9, 10, 6, 8, 3, 3, 2.5], .1, 50.),
            ('armature', [.015]*7, .001, .3),
            ('frictionloss', [.25, .15, .12, .15, .12, .12, .06], .001, 2.)]:
        params.add(sysid.Parameter(name, np.log(init[-n:]), np.full(n, np.log(lo)),
                                   np.full(n, np.log(hi))))
    params.add(sysid.Parameter('delay_ms', 3., 0., 40.))
    return params


class Replay:
    """Open-loop target replay. A thread owns its writable model and MjData."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.model, _ = build_model(D435_CUBE)
        m = self.model
        # Free space only. Assume ideal gravity compensation. The actual
        # per-command feedforward was not logged. Keep velocity-dependent bias.
        m.opt.gravity[:] = 0
        m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        self.steps = round(DT / m.opt.timestep)
        assert np.isclose(self.steps * m.opt.timestep, DT)
        names = [f'joint{j+1}' for j in range(7)]
        self.qa = np.array([m.joint(n).qposadr[0] for n in names])
        self.dof = np.array([m.joint(n).dofadr[0] for n in names])
        self.arm = np.array([m.actuator(n).id for n in names])
        self.jaws = [m.actuator(f'gripper_joint{j}').id for j in (1, 2)]
        self.j4 = m.joint('joint4').range[1]
        self.local = threading.local()
        self.states = []
        for e in episodes:
            d = mj.MjData(m)
            d.qpos[self.qa] = e.q[0]
            d.qvel[self.dof] = e.v[0]
            for j, pos in enumerate((JAW, -JAW), 1):
                d.joint(f'gripper_joint{j}').qpos[0] = pos
            spec = mj.mjtState.mjSTATE_FULLPHYSICS
            z = np.empty(mj.mj_stateSize(m, spec))
            mj.mj_getState(m, d, z, spec)
            self.states.append(z)

    def simulate(self, p, indices):
        # Bound rollout memory for parallel finite differences. Do not split
        # continuous recordings or reinitialize them at batch boundaries.
        if len(indices) > 4:
            return [q for j in range(0, len(indices), 4)
                    for q in self.simulate(p, indices[j:j+4])]
        if not hasattr(self.local, 'pair'):
            model = copy.copy(self.model)
            self.local.pair = model, mj.MjData(model)
        m, d = self.local.pair
        m.actuator_gainprm[self.arm, 0] = p['kp']
        m.actuator_biasprm[self.arm, 1] = -np.asarray(p['kp'])
        m.actuator_biasprm[self.arm, 2] = -np.asarray(p['kv'])
        m.dof_armature[self.dof] = p['armature']
        m.dof_frictionloss[self.dof] = p['frictionloss']
        mj.mj_setConst(m, d)
        # Delay via causal interpolation between two past samples. Each input
        # is held over the next interval. Zero delay means u[k] -> q[k+1].
        delay = p['delay_ms'] / (DT*1000)
        lag, frac = int(delay), delay % 1
        n = max(len(self.episodes[i].t) for i in indices) - 1
        cmd = np.zeros((len(indices), n, m.nu))
        cmd[:, :, self.jaws] = [JAW, -JAW]
        for row, i in enumerate(indices):
            u = self.episodes[i].u
            a = np.clip(np.arange(n)-lag, 0, len(u)-1)
            b = np.clip(np.arange(n)-lag-1, 0, len(u)-1)
            cmd[row][:, self.arm] = (1-frac)*u[a]+frac*u[b]
        z = np.stack([self.states[i] for i in indices])
        states, _ = rollout.rollout(m, d, z, np.repeat(cmd, self.steps, axis=1))
        samples = states[:, self.steps-1::self.steps]
        if not np.allclose(samples[:, -1, 0], n*DT) or not np.isfinite(samples).all():
            raise RuntimeError("Diverged simulation")
        q = samples[:, :, 1+self.qa]
        return [np.vstack([self.episodes[i].q[0], q[r, :len(self.episodes[i].t)-1]])
                for r, i in enumerate(indices)]

    def fk(self, q):
        m = self.model
        d = mj.MjData(m)
        tip = m.site('jaw_center').id
        xyz, matrices = np.empty((len(q), 3)), np.empty((len(q), 9))
        for i, row in enumerate(q):
            d.qpos[self.qa] = row
            mj.mj_fwdPosition(m, d)
            xyz[i] = d.site_xpos[tip]
            matrices[i] = d.site_xmat[tip]
        return xyz, matrices


def fit(replay, jobs, iters, train=TRAIN, fit_j1=False):
    params = parameters(fit_j1)
    initial = params.as_vector()
    n = 7 if fit_j1 else 6
    prior = np.r_[np.full(2*n, 1.2), np.full(n, 1.), np.full(n, 2.), 15.]
    order = sorted(train, key=lambda i: len(replay.episodes[i].q)) if fit_j1 else train

    def residual(x, _):
        parts = []
        for i, sim in zip(order, replay.simulate(decode(x, fit_j1), order)):
            err = np.rad2deg(sim - replay.episodes[i].q)
            parts.append(err[1:].ravel())
            # A small weight on the 20ms velocity mismatch, equivalent to 25 ms.
            parts.append((1.25 * (err[2:]-err[:-2])).ravel())
        parts.append(2.0*(x-initial)/prior)
        return parts, None, None

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        _, result = sysid.optimize(params, residual, optimizer='scipy', workers=pool.map,
                                   max_iters=iters, diff_step=2e-4, x_scale='jac',
                                   ftol=1e-5, xtol=1e-5, gtol=1e-5)
    return decode(result.x, fit_j1), dict(nfev=result.nfev, status=result.status,
                                  message=result.message, cost=result.cost,
                                  active_mask=result.active_mask)


def to_json(data):
    return json.dumps(data, indent=2, allow_nan=False, default=lambda x:x.tolist())+'\n'


def errors(replay, episode, sim):
    real_xyz, real_rot = replay.fk(episode.q)
    xyz, rot = replay.fk(sim)
    # trace(R_real^T R_sim) is the flattened Frobenius product.
    cos = (np.sum(rot*real_rot, axis=1)-1.)/2.
    return dict(q=np.rad2deg(sim-episode.q),
                pos_mm=np.linalg.norm(real_xyz-xyz, axis=1)*1000,
                angle_deg=np.rad2deg(np.arccos(np.clip(cos, -1, 1))),
                real_xyz=real_xyz, sim_xyz=xyz, sim_q=sim)


def rms(x, axis=None):
    return np.sqrt(np.mean(x*x, axis=axis))


def summarize(series, episodes, indices, moving=False):
    segments = []
    for i in indices:
        s, e = series[i], episodes[i]
        mask = np.max(np.abs(e.v), axis=1) > .05 if moving else np.ones(len(e.t), bool)
        mask[0] = False  # initialized from the recording
        vel = np.deg2rad(s['q'][2:]-s['q'][:-2]) / (2*DT)
        segments.append((s['q'][mask], s['pos_mm'][mask],
                         s['angle_deg'][mask], vel[mask[2:]]))
    q, pos, angle, v = [np.concatenate(a) for a in zip(*segments)]
    if not len(q):
        return dict(n=0)
    return dict(n=len(q), q_rmse_deg=rms(q), per_joint_deg=rms(q, axis=0),
                velocity_rmse_rad_s=rms(v) if len(v) else None, tcp_rmse_mm=rms(pos),
                tcp_within_mm={str(d):int((pos <= d).sum()) for d in (2, 3, 5, 10)},
                tcp_mean_mm=np.mean(pos), tcp_p95_mm=np.percentile(pos, 95),
                tcp_max_mm=np.max(pos), rotation_rmse_deg=rms(angle))


def evaluate(replay, p, output):
    cases = dict(project_pd=nominal(ARM_KP, ARM_KD), teleop_pd=nominal(MIT_KP, MIT_KD),
                 initial=decode(parameters().as_vector()), identified=p)
    # Post-hoc sensitivity check only. No further optimization or model selection.
    cases['j1_project_sensitivity'] = dict(p, kp=np.r_[ARM_KP[0], p['kp'][1:]],
                                         kv=np.r_[ARM_KD[0], p['kv'][1:]])
    eps = replay.episodes
    all_ids = TRAIN+TEST
    groups = dict(train=TRAIN, test=TEST, test_moving=TEST)
    clear = tuple(i for i in TEST if max(eps[i].q[:, 3].max(), eps[i].u[:, 3].max()) <= replay.j4)
    if clear:
        groups['test_clear'] = clear
    aggregate = list(groups)
    groups.update({eps[i].name: (i,) for i in all_ids})
    metrics, traces = {}, {}
    for name, pars in cases.items():
        series = [errors(replay, e, sim)
                  for e, sim in zip(eps, replay.simulate(pars, all_ids))]
        metrics[name] = {key:summarize(series, eps, ids, key == 'test_moving')
                         for key, ids in groups.items()}
        for e, s in zip(eps, series):
            traces.update({f'{e.name}/{key}':a for key, a in dict(
                time_ns=e.t, measured_q=e.q, commanded_q=e.u, real_fk=s['real_xyz']).items()})
            for key in ('sim_q', 'sim_xyz', 'pos_mm', 'angle_deg'):
                traces[f'{e.name}/{name}/{key}'] = s[key]
        for group in aggregate:
            z = metrics[name][group]
            if not z['n']:
                continue
            print(name, group, 'joint RMSE (deg)', round(z['q_rmse_deg'], 4),
                  'TCP RMSE (mm)', round(z['tcp_rmse_mm'], 3), 'P95', round(z['tcp_p95_mm'], 3))
    np.savez_compressed(output/'replay.npz', **traces)
    (output/'metrics.json').write_text(to_json(metrics))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--iters', type=int, default=30)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    episodes = read_h5(args.data)
    if len(episodes) != 8:
        raise ValueError("Use next_sysid_sessions for multi-session, seven-axis identification")
    replay = Replay(episodes)
    p, result = fit(replay, args.jobs, args.iters)
    record = dict(parameters=p, optimizer=result, engine=mj.__version__,
                  note='Offline equivalent model only. Do not send these values to hardware.',
                  train=TRAIN, test=TEST, frozen_joints=['J1'],
                  jobs=args.jobs, max_iters=args.iters, j4_upper_rad=replay.j4,
                  j4_exceedances=[dict(episode=e.name, command=np.sum(e.u[:, 3] > replay.j4),
                                       measured=np.sum(e.q[:, 3] > replay.j4)) for e in episodes],
                  samples=[len(e.q) for e in episodes], data_file=args.data.name,
                  dt=DT, physics_dt=replay.model.opt.timestep,
                  sha256={f.name:sha256(f) for f in (args.data, D435_CUBE, URDF,
                           Path(__file__), Path(__file__).with_name('model.py'))})
    (args.output/'fit.json').write_text(to_json(record))
    evaluate(replay, p, args.output)


if __name__ == '__main__':
    main()
