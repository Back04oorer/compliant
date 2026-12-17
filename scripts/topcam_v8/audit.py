"""Offline only. Run in the prepared bundle with PYTHONPATH=. and the local dataset path."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from sim.piper_fast_grasp import legion_live as live, student_trial as st
from sim.piper_fast_grasp.legion_data import ACK, T, trials
from sim.piper_fast_grasp.legion_audit import inference

BASE = Path("outputs/pose_student/topcam_center_20x30_02/fit/student.pt")


@torch.no_grad()
def replay(root):
    ctrl = live.LegionStudent(BASE)
    s = ctrl.sensor
    groups = trials(root/"trials.jsonl.gz")
    refs = {k:a for part in ("train", "valid", "test")
            for k,a in np.load(root/f"ref_{part}.npz").items() if len(a)}
    n, valid, triggered, score_err = 0, 0, 0, 0.
    timing = []
    all_times = []
    for meta, rows in groups:
        key = meta["bag"]+"_"+str(meta["trial"])
        if key not in refs:
            continue
        a = refs[key]
        force, prob, ok = inference(s.net, s.ck, torch.tensor(a[None], dtype=torch.float32))
        ctrl.progress = None
        ctrl.begin()
        clock = SimpleNamespace(now=rows[0]["monotonic"])
        clock.monotonic = lambda: clock.now
        on = False
        with patch.object(live, "time", clock):
            for i, row in enumerate(rows[:len(a)]):
                clock.now = row["monotonic"]
                state = SimpleNamespace(q=row["q_in"], qd=row["qd_in"], width=row["width_in"],
                                        stamp=row["feedback_time"], joint_stamp=row["joint_time"])
                before = perf_counter()
                ctrl.predict(state, np.array(row["pose"]))
                on |= ctrl.yielding
                packet = dict(q=row["q"], qd=row["qd"], target=row["target"], width=row["width"],
                              joint_stamp=row["joint_time"], ack=clock.now, action_id=row["action_id"])
                mid = perf_counter()
                ctrl.accept_receipt(packet, row["action_id"], row["target"])
                after = perf_counter()
                timing.append((after-mid)*1000)
                all_times.append((after-before)*1000)
                np.testing.assert_allclose(s.history[-1], a[i], atol=1e-9, rtol=0)
                assert s.valid == bool(ok[0,i])
                score_err = max(score_err, abs(s.score-float(prob[0,i])))
                expected = force[0,i] if prob[0,i] >= .65 else torch.zeros(3)
                torch.testing.assert_close(s.force[0], expected, atol=1e-5, rtol=1e-5)
                if meta["bag"].startswith("20261215_"):
                    n += 1
                    valid += int(s.valid)
        if meta["bag"].startswith("20261215_"):
            triggered += int(on)
        ctrl.end()
    assert score_err < 1e-5 and n == 162 and valid == 150
    print("replay", len(all_times), "held-out", n, "valid", valid, "yielding trials", triggered,
          "max score error", score_err, "ms P50/P95/P99 observer", np.percentile(timing,[50,95,99]),
          "controller total", np.percentile(all_times,[50,95,99]))


def episode(root, seed, axis, newtons, duration, onset=20, tick_ms=10, jaw_ms=78, *,
            candidate=None, delay=2, camera_lag=0, registration=None, verify=False, cadence=None,
            trace=None):
    # Reproduce the offline packet delays. Both controllers get only past positions.
    ctrl = live.LegionStudent(BASE)
    p = ctrl.env
    if candidate is not None:
        # Local mock RPC only. Check the packaged residual and original base
        # first. Never change the digest pin or install a different checkpoint.
        from sim.piper_fast_grasp.mit_student import load
        actor = load(candidate)
        for field in ("control_hz","scene_name","lift_feedback","centered","fast_close"):
            if getattr(actor,field) != getattr(ctrl.actor,field):
                raise ValueError(f"Mismatched candidate {field}")
        ctrl.actor = actor
    p.delayed_gripper(tau_ms=jaw_ms, delay_steps=delay)
    # Slow command cadence stress test. Keep the 100 Hz controller and jaw
    # command limits unchanged while the physical plant holds each command longer.
    if tick_ms != 10:
        p.control_hz = 1000/tick_ms
    cal = json.loads(Path("config/student_right_gripper.json").read_text())
    options = {"bias_xy":[0.,0.]}
    if registration is not None and "layout" in registration:
        options["box_xy_yaw"] = registration["layout"]
    p.reset(seed=seed, options=options)
    frames = []
    offset = np.zeros(3)
    if registration is not None:
        if "layout" not in registration:
            np.testing.assert_allclose(p.seen, registration["truth"], atol=1e-6, rtol=0)
        offset = np.array(registration["estimate"][:3])-p.seen[:3]
    area = SimpleNamespace(center=np.r_[p.layout_center, p.surface+.020], half_span=p.layout_half_span)
    a = np.load(root/"ref_test.npz")
    age = np.concatenate([np.rint((v[:,ACK]-v[:,T])*1000).astype(int)+2
                          for k,v in a.items() if k.startswith("20261215_") and len(v)])
    rng = np.random.default_rng(seed+407)
    age = np.roll(age, int(rng.integers(len(age))))
    if cadence is not None:
        if not verify:
            raise ValueError("Clock replay is for offline validation only")
        # Repeat only the archived timing sequence after the failed trial
        # ended. No recorded actions, positions or forces enter the policy.
        intervals = np.resize(cadence['intervals'],ctrl.max_steps+2)
        elapsed = np.r_[0,intervals.cumsum()]
        age = np.asarray(cadence['age'])
        p.new_camera_frame = lambda j: j==0 or elapsed[j]*30//1000 != elapsed[j-1]*30//1000
    span = rng.integers(25,32,size=(1200,4))[:,[0,0,1,1,2,2,3]]
    lag = rng.integers(0,3,size=(1200,4))[:,[0,0,1,1,2,2,3]]
    clock = SimpleNamespace(now=10.)
    clock.monotonic = lambda: clock.now
    state = SimpleNamespace(ready=True, js_ready=False, effort=0., stamp=10., joint_stamp=10.)
    samples = [p.q.copy()]
    contacts = p._contacts

    def sample():
        samples.append(p.q.copy())
        return contacts()

    def read(t):
        q = np.array([samples[k][j] for j,k in enumerate(np.maximum(0,t))])
        return np.deg2rad(np.round(np.rad2deg(q),3))

    held = []
    packet = {}
    def rpc(op, **r):
        if op == "start":
            assert r == dict(profile=ctrl.profile, control_hz=100, phase="run")
            return [*state.q, state.width]
        if op == "hold":
            held.append(r)
            return
        if op == "observe":
            return
        assert op == "target"
        packet.update(r)
        target = np.array(r["target"])
        gap = st.jaw_gap_limit(target[7], state.width, fast_close=ctrl.fast_close)
        assert abs(target[7]-state.width) <= gap and abs(target[7]-p.target[7]) <= .16*ctrl.period+1e-8
        p.target = target
        return dict(ack=clock.now-.002, q=state.q, qd=state.qd, target=r["target"],
                    action_id=r["action_id"], joint_stamp=state.joint_stamp, width=state.width)

    trial = st.StudentTrial(ctrl, area, rpc)
    active = 0
    applied_ms = yielding_ms = 0
    first_force_ms = last_force_ms = None
    limit_elapsed_ms = None
    wait = 0
    start = None
    tip_low = np.inf
    width_at_rise = rise_s = None
    request_s = request_width = None
    close_s = None
    with patch.object(live, "time", clock), patch.object(st, "time", clock), patch.object(p,"_contacts",sample):
        for i in range(ctrl.max_steps+1):
            now_ms = i*tick_ms
            step_ms = tick_ms
            if cadence is not None:
                now_ms,step_ms = int(elapsed[i]),int(intervals[i])
                p.control_hz = 1000/step_ms
            assert len(samples)==now_ms+1
            ms = max(0,now_ms-int(age[i%len(age)]))
            state.joint_stamp = 10.+ms*.001
            k = ms-lag[i]
            state.q = read(k)
            state.qd = (state.q-read(k-span[i]))*1000/span[i]
            state.width = p.feedback()[1]
            load = np.max(np.abs(p.data.actuator_force[p.jaws]))
            state.effort = cal["onset_effort_N"] + (cal["loaded_effort_N"]-cal["onset_effort_N"])*np.clip(
                load/cal["simulated_amplitude"], 0., 1.)
            if not camera_lag and registration is None:
                if p.new_camera_frame(i):
                    stamp = clock.now
                    pose = p.seen.astype(float)
            elif p.new_camera_frame(i):
                image = p.seen.astype(float)
                image[:3] += offset
                if i == 0:
                    pose = image if registration is None else np.array(registration["estimate"])
                    stamp = clock.now - camera_lag*.001
                    # Static registration frames were already in flight at start.
                    for k in range(-int(camera_lag*30/1000),1):
                        if 10.+k/30 > stamp:
                            frames.append((10.+k/30,pose.copy()))
                else:
                    frames.append((10.+now_ms*.001, image))
            while frames and frames[0][0]+camera_lag*.001 <= 10.+now_ms*.001+1e-9:
                stamp,pose = frames.pop(0)
            if i == 0:
                try:
                    trial.start("run", state, pose, stamp)
                except ValueError as exc:
                    if not verify:
                        raise
                    return dict(seed=seed,axis="XYZ"[axis],newtons=newtons,duration=duration,onset=onset,
                                active=0,wait=0,result=str(exc),steps=0,measured=False,success=False,
                                width_at_rise_mm=None,grip_s=None,rise_s=None,top=False,table=False,
                                tick_ms=tick_ms,jaw_ms=jaw_ms,delay=delay,camera_lag=camera_lag)
            clock.now = 10.+now_ms*.001+.002
            state.stamp = clock.now
            try:
                trial.tick(state, pose, stamp)
            except ValueError as exc:
                if verify and str(exc).startswith("柔顺响应超出"):
                    limit_elapsed_ms = round(1000*(ctrl.total_response+clock.now-ctrl.response_start))
                trial.stop(str(exc), terminal=True)
                break
            if trial.mode == "done":
                break
            wait += int(packet["compliance"].get("grip_wait",False))
            if ctrl.yielding:
                active += 1
                if start is None:
                    start = i
            if not packet:
                raise ValueError("No initial target")
            wrench = p.data.xfrc_applied[p.model.body("gripper_base").id]
            wrench[:] = 0
            if onset*tick_ms <= now_ms < (onset+duration)*tick_ms:
                wrench[axis] = newtons
                if newtons:
                    if first_force_ms is None:
                        first_force_ms = now_ms
                    last_force_ms = now_ms+step_ms
                    applied_ms += step_ms
                    yielding_ms += step_ms*int(ctrl.yielding)
            if request_s is None and packet["action"][2] > 0 and state.width < .060:
                request_s = now_ms*.001
                request_width = round(state.width*1000,3)
            if close_s is None and p.target[7] < p.width-.002:
                close_s = now_ms*.001
            if trace is not None:
                trace.append(dict(ms=now_ms,opening_mm=round(1000*state.width,3),
                                  xyz_mm=(1000*p.data.site_xpos[p.tip]).round(3).tolist(),
                                  target_mm=round(1000*p.target[7],3),
                                  tip_mm=round(1000*float(p.data.site_xpos[p.tip,2]-p.surface),3),
                                  lift_mm=round(1000*float(p.data.xpos[p.box_body,2]-p.start_z),3),
                                  z_command_mm=round(1000*packet["action"][2],3)))
            _, _, _, _, info = p.step(packet["action"])
            h = p.data.site_xpos[p.tip,2]
            tip_low = min(tip_low,h)
            if width_at_rise is None and tip_low-p.surface < .04 and h-tip_low >= .005:
                width_at_rise = round(p.width*1000,3)
                rise_s = (now_ms+step_ms)*.001
            p.done = False
            if info["lost"]:
                trial.stop("lost", terminal=True)
                break
        else:
            if verify:
                # Duplicate receipt timestamps can leave fewer accepted commands
                # than elapsed ticks. Treat exhaustion as a failed trial.
                trial.stop("audit clock limit", terminal=True)
    assert held and not ctrl.live
    if verify:
        measured = trial.status.startswith("Measured")
        measured_s = now_ms*.001 if measured else None
        contact_all = min_lift = hold_span = None
        if measured:
            if cadence is not None:
                # Hold the last accepted target while the physical model
                # continues at 1 kHz. The camera is no longer sampled.
                p.control_hz = 1000/tick_ms
                p.new_camera_frame = lambda j: False
            for _ in range(int(np.ceil(1001/tick_ms))):
                p.step(packet["action"])
                p.done = False
        last = p.samples[-1001:]
        success = False
        if measured and len(last)==1001:
            xyz = np.stack([s[2] for s in last])
            contact_all = bool(all(s[1] for s in last))
            min_lift = float(xyz[:,2].min()-p.start_z)
            hold_span = float(np.linalg.norm(np.ptp(xyz,axis=0)))
            success = bool(not p.table_touch and not p.top_touch and contact_all
                           and min_lift >= .2 and hold_span <= .003)
        return dict(seed=seed,axis="XYZ"[axis],newtons=newtons,duration=duration,onset=onset,active=active,
                    applied_ms=applied_ms,yielding_ms=yielding_ms,
                    limit_elapsed_ms=limit_elapsed_ms,
                    first_force_ms=first_force_ms,last_force_ms=last_force_ms,
                    wait=wait,start=start,result=trial.status,steps=trial.steps,measured=measured,success=success,
                    close_s=close_s,contact_all=contact_all,min_lift_m=min_lift,hold_span_m=hold_span,
                    request_s=request_s,request_width_mm=request_width,measured_s=measured_s,
                    rise_s=rise_s,width_at_rise_mm=width_at_rise,grip_s=p.first_grasp_s,top=bool(p.top_touch),
                    table=bool(p.table_touch),tick_ms=tick_ms,jaw_ms=jaw_ms,delay=delay,camera_lag=camera_lag)
    return dict(seed=seed, axis="XYZ"[axis], newtons=newtons, duration=duration, active=active, wait=wait,
                start=start, result=trial.status, steps=trial.steps, hold_last=held[-1]["keep_target"])


def job(row):
    return episode(*row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--closed", type=int, default=0)
    cli.add_argument("--tick-ms", type=int, choices=(10,14), default=10)
    cli.add_argument("--jaw-ms", type=int, choices=(78,110,140), default=78)
    args = cli.parse_args()
    if args.closed:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        jobs = [(args.root, 356000+i, 0, 0, 0) for i in range(args.closed)]
        jobs += [(args.root, 356000, axis, force, dur) for axis in range(3)
                 for force,dur in ((5,20),(-5,20),(18,200))]
        jobs = [(*job_args,20,args.tick_ms,args.jaw_ms) for job_args in jobs]
        with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(job, jobs))
        for r in results:
            print(json.dumps(r, ensure_ascii=False))
        print("clean", Counter((r["result"], r["active"]>0) for r in results if not r["newtons"]))
    else:
        replay(args.root)
