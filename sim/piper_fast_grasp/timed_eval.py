"""Check a frozen timed Student at 1 kHz, including one full second of world-frame stillness."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .deadline_env import DeadlineCubeEnv, spatial_observation
from .gpu_policy import load_actor
from .run_record import write_json


class AuditEnv(DeadlineCubeEnv):
    # Record the entire two seconds even if the actor finishes early.
    hold_seconds = np.inf

    def reset(self, **kwargs):
        self.samples = []
        return super().reset(**kwargs)

    def _contacts(self):
        grip, supported, load = super()._contacts()
        cube = self.data.body(self.box_body).xpos
        rel = self.data.site_xmat[self.tip].reshape(3, 3).T @ (cube-self.data.site_xpos[self.tip])
        self.samples.append((self.data.time-self.start_time, grip and not supported, cube.copy(), rel))
        return grip, supported, load


def timings(env):
    anchor = None
    first_height = first_hold = first_still = None
    run = best = 0
    xyz = np.stack([sample[2] for sample in env.samples])
    dt = env.model.opt.timestep
    count = round(1/dt)
    for i, (t, grip, cube, relative) in enumerate(env.samples):
        if not grip or cube[2]-env.start_z < env.lift_target:
            anchor, run = None, 0
            continue
        if first_height is None:
            first_height = round(t, 6)
        if anchor is None or np.linalg.norm(relative-anchor) > .003:
            anchor, run = relative, 0
        run += 1
        best = max(best, run)
        if run >= count and first_hold is None:
            first_hold = round(t, 6)
        # Require endpoints a full second apart for the additional stationary test.
        if run > count and first_still is None:
            if np.linalg.norm(np.ptp(xyz[i-count:i+1], axis=0)) <= .003:
                first_still = round(t, 6)
    return dict(first_20cm_s=first_height, contact_hold_s=first_hold, stationary_finish_s=first_still,
                max_contact_hold_s=round(best*dt, 6), table_contact=env.table_touch,
                passed=first_still is not None and first_still < 2. and not env.table_touch)


def from_recording(env, record):
    measured = np.array(record['recorded_inputs']['pose'])
    inputs = record['recorded_inputs']
    env.reset(seed=165107, options={'box_xy_yaw':record['layout']})
    d = env.data
    d.qpos[env.qa] = inputs['q_in']
    width = float(inputs['width_in'])
    d.qpos[env.fingers] = [width/2,-width/2]
    d.qvel[env.dofs] = inputs['qd_in']
    env.jaw_target = width/2
    mujoco.mj_forward(env.model, d)
    origin = d.joint('box_free').qpos.copy()
    def rotation(q):
        return Rotation.from_quat(np.roll(q, -1))
    offset = rotation(origin[3:]).inv()*rotation(measured[3:])
    def sensor(obs):
        pose = obs[:7].astype(float)
        obs[:3] = pose[:3]+measured[:3]-origin[:3]
        obs[3:7] = np.roll((rotation(pose[3:])*offset).as_quat(), 1)
        return obs
    return sensor


def init(path, spatial):
    global actor, env, encode
    encode = spatial
    env, actor = AuditEnv(), load_actor(path).eval()


def lap(job):
    iterations, seed, layout, record, trace_path = job
    env.model.opt.noslip_iterations = iterations
    obs, _ = env.reset(seed=seed, options={'box_xy_yaw':layout} if layout is not None else {})
    sensor = None
    if record:
        sensor = from_recording(env, record)
        obs = env._observe()
    frames = [env.data.qpos.copy()] if trace_path else []
    holds = [0.]
    while not env.done:
        inputs = sensor(obs) if sensor else obs
        action = actor.predict(spatial_observation(env, inputs) if encode else inputs)[0]
        obs, *_ = env.step(action)
        if trace_path:
            frames.append(env.data.qpos.copy())
            holds.append(env.hold_time)
    result = dict(seed=seed, recorded_inputs=bool(record), noslip_iterations=iterations,
                  grasp_s=env.first_grasp_s, peak_m=env.best_lift, **timings(env))
    if trace_path:
        np.savez_compressed(trace_path, qpos=np.stack(frames), hold_s=holds, dt=.02, z0=env.start_z)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--recording',type=Path)
    args=parser.parse_args()
    cfg=json.loads((args.run/'config.json').read_text())
    layout=json.loads(Path(cfg['recorded_layout']).read_text())['xy_yaw']
    jobs=[(n,123000,layout,None,args.run/f'audit_{n}.npz') for n in (0,4,8,16,24)]
    jobs.extend((n,s,None,None,None) for n in (0,16) for s in cfg['heldout'])
    if args.recording:
        record=json.loads(args.recording.read_text())
        jobs.extend((n,165107,None,record,None) for n in (0,16))
    with ProcessPoolExecutor(10,initializer=init,initargs=(args.run/'student.pt',cfg.get('spatial_observation',False))) as pool:
        write_json(args.run/'audit.json',list(pool.map(lap,jobs)))


if __name__=='__main__':
    main()
