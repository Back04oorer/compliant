"""Run from the isolated J bundle in its preview interpreter. No camera, ROS or CAN."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from sim.piper_fast_grasp import student_right as right, student_trial as trial
from sim.piper_fast_grasp.cube_visibility import gripper_occlusion
from sim.piper_fast_grasp.model import build_model, D435_20261214
from sim.piper_fast_grasp.topcam_deploy import REPORT
import mujoco


class Startup(unittest.TestCase):
    def test_preload_requires_run_and_reuses_tracker(self):
        import io
        from sim.piper_fast_grasp import topcam_deploy, legion_live
        from contextlib import ExitStack
        import logging
        self.addCleanup(logging.disable, logging.root.manager.disable)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(right.os.environ, BRIAN_STUDENT_TOPCAM="centered",
                                           BRIAN_STUDENT_MUX_ID="fake", DISPLAY="mock"))
            live = stack.enter_context(patch.object(right, "run"))
            ui = stack.enter_context(patch.object(topcam_deploy, "Window"))
            camera = stack.enter_context(patch.object(right.rs, "pipeline"))
            tracker = stack.enter_context(patch.object(right, "Tracker"))
            for token in (b"", b"\n", b"stop\n", b"RUN\n"):
                stream = SimpleNamespace(buffer=io.BytesIO(token))
                with patch.object(right.sys, "stdin", stream):
                    right.run_topcam("centered", after_homing=True, wait_run=True)
                if token != b"RUN\n":
                    ui.assert_not_called()
            camera.assert_not_called()
            ui.assert_called_once()
            self.assertEqual(tracker.call_count, 4)
            ui.return_value.run.call_args.args[1]()
            self.assertIs(live.call_args.kwargs["tracker"], tracker.return_value)
            self.assertTrue(live.call_args.kwargs["after_homing"])

    def test_native_output_restored_on_error(self):
        import contextlib
        import io
        import os
        before = [os.fstat(fd).st_ino for fd in (1,2)]
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaisesRegex(RuntimeError,"model"):
            with right.quiet_preload():
                os.write(2,b"preload failure")
                raise RuntimeError("model")
        self.assertIn("preload failure",errors.getvalue())
        self.assertEqual(before,[os.fstat(fd).st_ino for fd in (1,2)])

    def test_offline_cannot_open_camera_or_preload(self):
        with patch.object(right, "Tracker") as tracker, patch.object(right.rs, "pipeline") as camera:
            with self.assertRaises(ValueError):
                right.run_topcam("centered", offline=True, wait_run=True)
            camera.assert_not_called()
            tracker.assert_not_called()


class Tracking(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[600.,0.,320.],[0.,600.,240.],[0.,0.,1.]])
        self.base = np.diag([1.,-1.,-1.,1.])
        self.base[2,3] = .622
        self.T = np.eye(4)
        self.T[2,3] = .600
        self.pose = np.array([0.,0.,.022,1.,0.,0.,0.])
        self.tip = np.array([.01,.01,.048])
        self.depth = np.full((480,640), .62, np.float32)
        self.depth[220:260,300:340] = .58

    def track(self):
        self.frame = right.TrackedFrame(8,1.,None,self.depth)
        tracker = SimpleNamespace(est=SimpleNamespace(pose_last=object()), bounds=None,
                                  estimate_pose=lambda *args: self.T)
        feedback = SimpleNamespace(at=lambda _: (self.tip,.048))
        return right.track_frame(tracker,self.frame,self.K,self.base,self.pose,None,feedback)

    def test_center(self):
        self.track()
        self.assertEqual(self.frame.depth_source,"center")

    def test_partial(self):
        for z in (0.,.46):
            self.depth[235:246,315:326] = z
            self.track()
            self.assertEqual(self.frame.depth_source,"surrounding")
            np.testing.assert_allclose(self.frame.pose[:3],self.pose[:3],atol=1e-6)

    def test_only_local_foreground_near_jaw(self):
        for z, lateral, held in ((0.,.01,False),(.62,.01,False),(.43,.14,False),(.43,.01,True)):
            self.depth[220:260,300:340] = z
            self.tip[0] = lateral
            with self.assertRaises(ValueError):
                self.track()
            self.assertEqual(self.frame.occluded,held)
            self.assertIsNone(self.frame.pose)

    def test_hidden_descent_and_lift_then_visible(self):
        import torch
        tracker = SimpleNamespace(est=SimpleNamespace(pose_last=torch.eye(4)), bounds=None,
                                  estimate_pose=lambda *args: self.T)
        feedback = SimpleNamespace(at=lambda _: (self.tip,.040))
        self.depth[210:270,290:350] = .29
        self.tip[:] = self.pose[:3]
        frame = right.TrackedFrame(1,1.,None,self.depth)
        with self.assertRaises(ValueError):
            right.track_frame(tracker,frame,self.K,self.base,self.pose,self.tip+[0,0,.10],feedback)
        anchor = frame.occlusion_tip
        np.testing.assert_allclose(anchor,self.tip)
        self.tip[2] += .21
        self.T[2,3] -= .21
        frame = right.TrackedFrame(2,2.,None,self.depth)
        with self.assertRaises(ValueError):
            right.track_frame(tracker,frame,self.K,self.base,self.pose,anchor,feedback)
        self.assertTrue(frame.occluded)
        self.assertIsNone(frame.pose)
        self.assertIsNone(frame.occlusion_tip)
        self.depth[210:270,290:350] = .37
        frame = right.TrackedFrame(3,3.,None,self.depth)
        pose,_ = right.track_frame(tracker,frame,self.K,self.base,self.pose,anchor,feedback)
        np.testing.assert_allclose(pose[:3],self.tip,atol=1e-6)
        self.assertFalse(frame.occluded)

    def test_whole_camera_covered(self):
        self.depth.fill(.2)
        with self.assertRaises(ValueError):
            self.track()
        self.assertFalse(self.frame.occluded)

    def test_conflicting_visible_pose(self):
        self.depth[220:260,300:340] = .44
        self.depth[220:260,350:390] = .58
        self.T[0,3] = .050
        with self.assertRaisesRegex(ValueError,"位置残差"):
            self.track()
        self.assertFalse(self.frame.occluded)

    def test_reproject_180317(self):
        # Last accepted state, action 126. Synthetic depth from the calibrated geometry.
        q=[0.07234389749516497, 1.0095507992310802, 0.04598942579005059, 0.899664869525517, -0.300720230118623, -0.5955063407804653, 1.12654021899226]
        pose=np.array([-0.5026899576187134, -0.0461638905107975, 0.024131180718541145, 0.9517527222633362, 0.016540588811039925, 0.0448903888463974, 0.30311381816864014])
        w=.048518
        m,_ = build_model(D435_20261214)
        d = mujoco.MjData(m)
        cam = json.loads(REPORT.read_text())
        K = np.array(cam["intrinsics"]["K"])
        base = np.array(cam["T_base_camera"])
        d.joint("box_free").qpos[:] = pose
        for i,x in enumerate(q):
            d.joint(f"joint{i+1}").qpos[0] = x
        for i,x in enumerate([w/2,-w/2]):
            d.joint(f"gripper_joint{i+1}").qpos[0] = x
        mujoco.mj_forward(m,d)
        tip = d.site("jaw_center").xpos
        center = base[:3,:3].T @ (pose[:3]-base[:3,3])
        pix = K @ center
        u,v = (pix[:2]/pix[2]).round().astype(int)
        T = np.eye(4)
        T[:3,3] = center
        # Unrendered background at table range. The complete cube ROI uses ray hits.
        depth = np.full((480,640),center[2]+.02)
        rot = base[:3,:3] @ np.linalg.inv(K)
        seen = 0
        for y in range(v-30,v+31):
            for x in range(u-30,u+31):
                idx = np.array([-1],np.int32)
                depth[y,x] = mujoco.mj_ray(m,d,base[:3,3].copy(),rot@np.array([x,y,1.]),None,1,-1,idx)
                if abs(x-u)<=4 and abs(y-v)<=4 and idx[0]==m.geom("grasp_box").id:
                    seen += 1
        print(f"18:03 action 126, simulated visible cube pixels {seen}/81")
        self.assertTrue(0 < seen < 25)
        with self.assertRaises(ValueError):
            right.depth_support(T,depth,K)
        self.assertTrue(gripper_occlusion(pose,tip,base,depth,K))
        self.pose,self.tip,self.K,self.base,self.T,self.depth = pose,tip,K,base,T,depth
        with self.assertRaises(ValueError):
            self.track()
        self.assertEqual(self.frame.depth_source,"occluded")


class Trial(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        clock = patch.object(trial,"time",SimpleNamespace(monotonic=lambda: self.now))
        clock.start()
        self.addCleanup(clock.stop)
        self.pose = np.array([-.5,-.04,.022,1.,0.,0.,0.])
        self.state = SimpleNamespace(q=np.zeros(7),qd=np.zeros(7),effort=0.,width=.076,
                                     stamp=1.,ready=True)
        self.ctrl = Mock(mit=True,timed=True,period=.01,policy_holds=True,profile="test",max_steps=300,
                         control_hz=100,live=True,yielding=True,fast_close=True,env=SimpleNamespace(start_joints=np.zeros(7)))
        self.ctrl.predict.return_value = np.zeros(5),np.r_[np.zeros(7),.076],np.zeros((2,3))
        self.ctrl.diagnostics.return_value = dict(yielding=True)
        self.calls = []
        def rpc(op,**kwargs):
            self.calls.append((op,kwargs))
            if op=="start":
                return [0.]*7+[.076]
            return dict(ack=self.now)
        self.run_j = trial.StudentTrial(self.ctrl,SimpleNamespace(center=self.pose[:3].copy()),rpc)
        self.run_j.start("run",self.state,self.pose,1.)

    def tick(self,pose=None,source="occluded",age=0.,can_age=0.):
        self.now += .033
        self.state.stamp = self.now-can_age
        return self.run_j.tick(self.state,pose,self.now-age,depth_source=source)

    def test_yield_and_reacquire(self):
        self.run_j.still_samples.append((.98,self.pose[:3]))
        for _ in range(10):
            self.tick()
            cmd = self.calls[-1][1]
            self.assertTrue(cmd["pose_held"])
            self.assertEqual(cmd["pose_time"],1.)
            self.assertEqual(cmd["current_pose_time"],1.)
            self.assertEqual(cmd["image_time"],self.now)
            self.assertEqual(cmd["current_pose"],self.pose.tolist())
            self.assertFalse(self.run_j.still_samples)
        visible = self.pose.copy()
        visible[0] += .003
        self.tick(visible,"center")
        self.assertFalse(self.calls[-1][1]["pose_held"])
        self.tick()
        self.assertEqual(self.calls[-1][1]["pose"],visible.tolist())

    def test_occlusion_for_entire_trial(self):
        self.ctrl.max_steps = 900
        self.ctrl.yielding = False
        for i in range(901):
            self.now = 1.+.01*(i+1)
            self.state.stamp = self.now
            self.run_j.tick(self.state,None,1.+.01*(1+3*(i//3)),
                            depth_source="occluded")
        self.assertEqual(self.run_j.steps,900)
        self.assertEqual(self.run_j.mode,"done")
        self.assertIn("unverified",self.run_j.status)
        self.assertFalse(any(op=="observe" for op,_ in self.calls))
        self.assertTrue(all(cmd["pose_time"]==1. and cmd["pose_held"]
                            for op,cmd in self.calls if op=="target"))

    def test_occluded_during_lift_then_score_new_measurements(self):
        lifted = self.pose.copy()
        lifted[2] += .21
        self.tick(lifted,"center")
        measured_at = self.now
        for _ in range(90):
            self.tick()
        self.assertEqual(self.run_j.steps,91)
        self.assertFalse(self.run_j.still_samples)
        self.assertEqual(self.calls[-1][1]["pose_time"],measured_at)
        for _ in range(31):
            self.tick(lifted,"center")
        self.assertEqual(self.run_j.mode,"run")
        self.tick(lifted,"center")
        self.assertEqual(self.run_j.mode,"done")
        self.assertIn("Measured",self.run_j.status)

    def test_stalled_frame_is_not_continuous_occlusion(self):
        self.tick()
        stamp = self.now
        for elapsed in (.10,.199,.201,.35,.45):
            self.now = stamp+elapsed
            self.state.stamp = self.now
            self.run_j.tick(self.state,None,stamp,depth_source="occluded")
        self.assertEqual(self.run_j.last,stamp+.199)
        self.now = stamp+.51
        self.state.stamp = self.now
        with self.assertRaisesRegex(ValueError,"300 ms"):
            self.run_j.tick(self.state,None,stamp,depth_source="occluded")

    def test_wait_does_not_extend_watchdog(self):
        for _ in range(9):
            self.tick(source="rejected")
        with self.assertRaisesRegex(ValueError,"300 ms"):
            self.tick(source="rejected")
        self.assertEqual(self.run_j.steps,0)

    def test_wait_resumes_with_fresh_data(self):
        for _ in range(7):
            self.tick(source="rejected")
        self.tick(self.pose,"center")
        self.assertEqual(self.run_j.steps,1)
        self.assertEqual(self.calls[-1][1]["image_time"],self.now)

    def test_pose_age_boundary(self):
        for age in (.1505, .180, .200):
            self.run_j.check_age(self.state, self.now-age)
            self.tick(self.pose, "center", age=age)
            self.assertEqual(self.calls[-1][1]["image_time"], self.now-age)
        self.assertEqual(self.run_j.steps,3)
        with self.assertRaisesRegex(ValueError,"0–200 ms"):
            self.run_j.check_age(self.state, self.now-.201)
        with self.assertRaisesRegex(ValueError,"0–150 ms"):
            self.tick(self.pose, "center", age=.180, can_age=.151)

    def test_command_gap_300ms_but_lift_gap_still_150ms(self):
        above = self.pose.copy()
        above[2] += .21
        for stamp in (1.,1.1,1.26):
            self.run_j.sustained(above, stamp)
        self.assertEqual(len(self.run_j.still_samples),1)
        self.now += .267
        self.tick(self.pose,"center")
        self.assertEqual(self.run_j.steps,1)
        self.now += .268
        with self.assertRaisesRegex(ValueError,"策略周期"):
            self.tick(self.pose, "center", age=.180)

    def test_no_camera_or_can_bypass(self):
        with self.assertRaises(ValueError):
            self.tick(can_age=.16)
        self.tick(age=.201)
        self.tick(source="rejected")
        self.assertEqual(self.run_j.steps,0)
        self.tick(self.pose,"center")
        self.assertEqual(self.run_j.steps,1)

    def test_outside_scoring_region_does_not_end_motion_or_pass(self):
        for dx, dz in ((.046,.21),(0.,.25)):
            pose = self.pose.copy()
            pose[:3] += [dx,0.,dz]
            for _ in range(35):
                self.tick(pose,"center")
            self.assertFalse(self.run_j.still_samples)
            self.assertEqual(self.run_j.mode,"run")
        self.assertEqual(self.run_j.steps,70)

    def test_no_lift_credit(self):
        lifted = self.pose.copy()
        lifted[2] += .21
        self.tick(lifted,"center")
        self.tick()
        self.assertFalse(self.run_j.still_samples)
        self.assertEqual(self.run_j.steps,2)
        self.assertNotIn("Measured",self.run_j.status)

    def test_start_requires_visible_pose(self):
        self.run_j.mode = "idle"
        with self.assertRaisesRegex(ValueError,"当前方块位姿"):
            self.run_j.start("run",self.state,None,1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
