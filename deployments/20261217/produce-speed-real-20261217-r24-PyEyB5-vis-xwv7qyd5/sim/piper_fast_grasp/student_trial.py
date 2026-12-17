"""Operator-controlled, bounded Student trial. All physical I/O goes through rpc."""
from collections import deque
import time

import numpy as np

from .measured_control import HOLD_SECONDS, LIFT_HEIGHT, MAX_A, MAX_V, PERIOD, slew

MAX_COMMAND_GAP = .300  # between MIT targets, including any wait for vision
MAX_POSE_AGE = .200  # capture to policy evaluation and command dispatch
MAX_HOLD_SAMPLE_GAP = .150  # continuity of measured lift verification
BATCH_SIZE = 10
STARTUP_SECONDS = .14
IK_JOINT_STEP = .055  # Training IK step cap (rad at 50 Hz).
STATIONARY_LEAD = .004  # rad of position error while starting from rest.
JAW_TRACKING_LEAD = .006  # Leave 2 mm before the independent ROS bridge rejects a target.
TOPCAM_CLOSE_LEAD = .016
# End the extra lead at the original 40 mm cube's nominal contact opening.
TOPCAM_CLOSE_FLOOR = .040 - JAW_TRACKING_LEAD


def jaw_gap_limit(command, measured, *, fast_close, normal=.008):
    """Allow the same 2 mm of feedback skew in the bridge and offline evaluator."""
    if fast_close and TOPCAM_CLOSE_FLOOR-1e-12 <= command < measured:
        return TOPCAM_CLOSE_LEAD + (normal-JAW_TRACKING_LEAD)
    return normal


def jaw_waypoint(desired, previous, measured, dt, *, fast_close=False):
    # Let the fingers catch up under load without forcing a reversal.
    delta = np.clip(desired-previous, -.16*dt, .16*dt)
    floor = measured-JAW_TRACKING_LEAD
    if fast_close:
        floor = min(floor, max(TOPCAM_CLOSE_FLOOR, measured-TOPCAM_CLOSE_LEAD))
    lower = min(0., floor-previous)
    upper = max(0., measured+JAW_TRACKING_LEAD-previous)
    return previous+np.clip(delta, lower, upper)


def mit_waypoint(desired, ref, state, dt, *, fast_close=False):
    """The same absolute seven-axis IK target goes to MuJoCo and the MIT follower."""
    return np.r_[desired[:7], jaw_waypoint(desired[7], ref[7], state.width, dt, fast_close=fast_close)]


def timed_waypoint(desired, ref, state, dt, elapsed, travel):
    """Legacy JS controller, including its original startup ramp."""
    # Bound the change from the last acknowledged waypoint, including on resume.
    phase = min(1., (elapsed+dt)/STARTUP_SECONDS)
    gain = phase*phase*(3.-2.*phase)
    # A fresh timestamp can carry an unchanged encoder reading. Until the arm
    # actually moves, do not accumulate a large lead over stationary encoders.
    q = np.asarray(state.q)
    request = desired[:7]-q
    lead = min(IK_JOINT_STEP, STATIONARY_LEAD+2.*travel)
    requested_q = q+request*min(1., lead/max(np.max(np.abs(request)), 1e-12))
    joint_delta = requested_q-ref[:7]
    budget = IK_JOINT_STEP*(dt/PERIOD)*gain
    scale = min(1., budget/max(np.max(np.abs(joint_delta)), 1e-12))
    joints = ref[:7]+scale*joint_delta

    return np.r_[joints, jaw_waypoint(desired[7], ref[7], state.width, dt*gain)]


def step_arrival_errors(state, desired, target, q_start):
    # N advances using fresh feedback. Allow lag on small policy waypoints
    # while requiring measurable progress on the largest requested motion.
    span = np.max(np.abs(desired[:7] - q_start))
    tolerance = np.clip(.8 * span, .0015, np.deg2rad(.60))
    errors = np.abs(desired[:7] - state.q)
    axis = int(np.argmax(errors))
    width_error = abs(state.width - desired[7])
    speed = np.max(np.abs(state.qd))
    pending = []
    if not np.max(np.abs(target - desired)) < .0002:
        pending.append("限速插值尚未到达目标")
    if not errors[axis] < tolerance:
        pending.append(f"J{axis+1} 差 {np.rad2deg(errors[axis]):.3f}°，允许 {np.rad2deg(tolerance):.3f}°")
    if not width_error < .0008:
        pending.append(f"夹爪差 {1000*width_error:.2f} mm，允许 0.80 mm")
    if not speed < .06:
        pending.append(f"关节速度 {speed:.3f} rad/s，允许 0.060 rad/s")
    return pending


class StudentTrial:
    def __init__(self, ctrl, area, rpc):
        self.ctrl, self.area, self.rpc = ctrl, area, rpc
        self.mode = "idle"
        self.anchor = self.frozen = None
        self.last_cube_pose = self.last_cube_stamp = None
        self.ref = None
        self.steps = 0
        self.hold_stamp = self.last_pose_stamp = None
        self.timed = getattr(ctrl, "timed", False)
        self.mit = getattr(ctrl, "mit", False)
        self.period = ctrl.period if self.mit else PERIOD
        self.motion = "MIT" if self.mit else "JS"
        self.still_samples = deque()
        self.last_feedback = None
        self.policy_holds = getattr(ctrl, "policy_holds", True)
        self.lift_height = LIFT_HEIGHT if self.policy_holds else .020
        self.status = f"MIT | N: {BATCH_SIZE} steps  G: run"

    def start(self, mode, state, pose, stamp):
        if self.mode != "idle" or mode not in ("step", "run"):
            return
        self.check_age(state, stamp)
        if not state.ready:
            raise ValueError("启动前未确认 MIT 保持")
        if self.anchor is None and max(abs(np.asarray(state.q)-self.ctrl.env.start_joints)) > .02:
            raise ValueError("起姿已偏移，请重新从 TUI 按 M 回位")
        if pose is None and self.last_cube_pose is None:
            raise ValueError("尚无有效的方块位姿")
        if self.mit and pose is None:
            raise ValueError("MIT Student 启动需要当前方块位姿")
        if pose is not None:
            self.last_cube_pose, self.last_cube_stamp = pose.copy(), stamp
        pose = self.last_cube_pose
        prediction = self.predict(state, pose, self.last_cube_stamp)
        _, target, tips, _ = prediction
        self.ctrl.check(state, pose, target, tips, self.area, self.anchor)
        self.check_age(state, stamp)
        options = dict(profile=self.ctrl.profile) if self.timed else {}
        if self.mit:
            options["control_hz"] = self.ctrl.control_hz
        self.ctrl.require_fresh(state)
        confirmed = self.rpc("start", phase=mode, **options)
        self.ref = np.asarray(confirmed, dtype=float)
        self.start_q = self.ref[:7].copy()
        self.start_travel = 0.
        self.velocity = np.zeros(8)
        self.ramp_elapsed = 0.
        self.started = self.last = time.monotonic()
        self.mode = mode
        self.ctrl.begin()
        self.status = f"{self.motion} {mode.upper()} | S: MIT hold"
        self.last_feedback = None
        self.frozen = prediction if mode == "step" and not self.timed else None
        self.steps += int(self.frozen is not None)
        self.batch_completed = 0
        self.awaiting_js = not self.mit
        self.skipped_stamp = None
        if self.anchor is None:
            self.anchor = pose.copy()

    def predict(self, state, pose, stamp):
        if self.timed:
            width = self.ref[7] if self.ref is not None else state.width
            action, desired, tips = self.ctrl.predict(state, pose, previous_opening=width)
        else:
            action, desired, tips = self.ctrl.predict(state, pose)
        inputs = dict(pose=pose.tolist(), pose_time=stamp, q_in=list(state.q),
                      qd_in=list(state.qd), width_in=state.width, effort_in=state.effort,
                      feedback_time=state.stamp)
        inputs["policy_action"] = action.tolist()
        if self.ctrl.live:
            inputs["compliance"] = self.ctrl.diagnostics()
        return action, desired, tips, inputs

    @staticmethod
    def check_age(state, stamp):
        now = time.monotonic()
        pose_age, can_age = now-stamp, now-state.stamp
        stale = []
        if not stamp <= now <= stamp + MAX_POSE_AGE:
            stale.append("FoundationPose 方块位姿")
        if not 0 <= can_age <= .15:
            stale.append("CAN 关节反馈")
        if stale:
            raise ValueError(f"{'和'.join(stale)}时间戳超出范围（位姿 {pose_age*1000:.0f} ms，"
                             f"允许 0–{MAX_POSE_AGE*1000:.0f} ms，CAN {can_age*1000:.0f} ms，允许 0–150 ms）")

    def stop(self, reason, *, terminal=False, keep_target=False):
        # Cancel local advancement before waiting for the independent CAN confirmation.
        active = self.mode in ("step", "run")
        if self.ctrl.yielding:
            terminal = True
            if keep_target and not reason.startswith(("Measured", "MIT | trial limit reached")):
                reason = "Response interrupted | MIT hold | R to reset"
        self.ctrl.end()
        self.mode = "done" if terminal else "idle"
        self.frozen = self.hold_stamp = None
        self.still_samples.clear()
        if active:
            self.status = "MIT hold unconfirmed"
            self.rpc("hold", reason=reason, keep_target=keep_target)
        self.status = reason

    def sustained(self, pose, stamp):
        above = pose is not None and pose[2]-self.anchor[2] >= self.lift_height
        if above and self.mit:
            # Keep the same lift scoring region without cutting the trajectory short.
            above = (np.linalg.norm(pose[:2]-self.anchor[:2]) <= .045
                     and pose[2]-self.anchor[2] <= self.lift_height+.045)
        if self.timed:
            samples = self.still_samples
            if not above or (samples and stamp-samples[-1][0] > MAX_HOLD_SAMPLE_GAP):
                samples.clear()
            if not above:
                return False
            if not samples or stamp > samples[-1][0]:
                samples.append((stamp, pose[:3].copy()))
            while len(samples) >= 2 and stamp-samples[1][0] >= HOLD_SECONDS-1e-9:
                samples.popleft()
            return (stamp-samples[0][0] >= HOLD_SECONDS-1e-9 and
                    np.linalg.norm(np.ptp([p for _, p in samples], axis=0)) <= .003)
        if not above:
            self.hold_stamp = self.last_pose_stamp = None
            return False
        if self.hold_stamp is None or stamp-self.last_pose_stamp > MAX_HOLD_SAMPLE_GAP:
            self.hold_stamp = stamp
        self.last_pose_stamp = stamp
        return stamp-self.hold_stamp >= HOLD_SECONDS

    def tick(self, state, pose, stamp, *, depth_source="center"):
        now = time.monotonic()
        moving = self.mode in ("step", "run")
        pose_late = now > stamp + MAX_POSE_AGE
        if not (moving and pose_late and 0 <= now-state.stamp <= .15):
            self.check_age(state, stamp)
        if self.mode == "verify":
            if not state.ready:
                raise ValueError("抬升验收时丢失 MIT 保持")
            passed = self.sustained(pose, stamp)
            if pose is None:
                self.status = "MIT hold | waiting to measure lift"
                return
            if pose[2]-self.anchor[2] < self.lift_height or np.linalg.norm(pose[:2]-self.anchor[:2]) > .045:
                self.mode, self.status = "done", "20 mm lift not sustained"
            elif passed:
                self.mode, self.status = "done", "Measured lift >=20 mm for 1 s"
            self.rpc("observe", pose=pose.tolist(), image_time=stamp, phase=self.mode, status=self.status)
            return
        if self.mode not in ("step", "run"):
            return
        if self.awaiting_js and not state.js_ready and now-self.started < .10:
            return
        self.awaiting_js = False
        if now > self.last + MAX_COMMAND_GAP and self.skipped_stamp is not None:
            raise ValueError(f"等待视觉更新期间，策略指令间隔超过 {MAX_COMMAND_GAP*1000:.0f} ms")
        confirmed = state.ready if self.mit else state.js_ready
        if not confirmed or now > self.last + MAX_COMMAND_GAP:
            raise ValueError(f"策略周期或 {self.motion} 模式中断")
        if not self.mit and max(map(abs, state.qd)) > (self.ctrl.env.joint_speed if self.timed else .55):
            raise ValueError("关节速度过高")
        if pose_late or (self.skipped_stamp is not None and stamp <= self.skipped_stamp):
            self.wait_for_pose(stamp)
            return
        held_pose = pose is None
        if held_pose:
            if self.mit:
                # Only a fresh RGB-D frame with local gripper evidence can
                # support a cached pose. Never advance its measurement time.
                if (depth_source != "occluded" or self.last_cube_pose is None
                        or stamp <= self.last_cube_stamp):
                    self.wait_for_pose(stamp)
                    return
            pose = self.last_cube_pose
        else:
            self.last_cube_pose, self.last_cube_stamp = pose.copy(), stamp
        if not self.policy_holds and not held_pose and pose[2]-self.anchor[2] >= self.lift_height:
            self.stop("MIT | verifying 20 mm lift", terminal=True, keep_target=True)
            self.mode = "verify"
            return
        if self.policy_holds and self.sustained(None if held_pose else pose, stamp):
            self.stop("Measured lift >=200 mm for 1 s", terminal=True, keep_target=True)
            self.rpc("observe", pose=pose.tolist(), image_time=stamp, phase=self.mode, status=self.status)
            return
        if self.timed and self.mode == "step" and self.batch_completed == BATCH_SIZE:
            self.stop(f"N {BATCH_SIZE}/{BATCH_SIZE} complete | MIT confirmed", keep_target=True)
            return
        if self.mit and self.steps >= self.ctrl.max_steps:
            reason = "MIT | trial limit reached"
            if held_pose:
                reason += " | occluded, lift unverified"
            self.stop(reason, terminal=True, keep_target=True)
            return
        feedback_stamp = getattr(state, "joint_stamp", None) or state.stamp
        if self.timed and self.last_feedback is not None and feedback_stamp <= self.last_feedback:
            return
        batch_by_arrival = self.mode == "step" and not self.timed
        if self.frozen is None:
            if batch_by_arrival and min(stamp, state.stamp) <= self.batch_arrival_stamp:
                self.wait_for_pose(self.batch_arrival_stamp)
                return
            if self.mit:
                snapshot = self.ctrl.prediction_state()
            prediction = self.predict(state, pose, self.last_cube_stamp)
            action, desired, tips, inputs = prediction
            if batch_by_arrival:
                self.ctrl.check(state, pose, desired, tips, self.area, self.anchor)
                self.frozen = prediction
                self.started = now
                self.steps += 1
        else:
            action, desired, tips, inputs = self.frozen
        dt = min(now-self.last, self.period)
        if dt <= 0:
            return
        if self.mit:
            target = mit_waypoint(desired, self.ref, state, dt,
                                  fast_close=getattr(self.ctrl, "fast_close", False))
            # MIT sends the predicted arm target directly. Only the jaw slews.
            self.ctrl.check(state, pose, target, tips, self.area, self.anchor)
            velocity = (target-self.ref)/dt
        elif self.timed:
            travel = max(self.start_travel, np.max(np.abs(state.q-self.start_q)))
            target = timed_waypoint(desired, self.ref, state, dt, self.ramp_elapsed, travel)
            velocity = (target-self.ref)/dt
        else:
            target, velocity = slew(desired, self.ref, self.velocity, dt)
        if not self.mit:
            tips = self.ctrl.check_segment(state, pose, target, self.area, self.anchor)
        action_id = self.steps + int(not batch_by_arrival)
        self.ctrl.require_fresh(state)
        result = self.rpc("target", target=target.tolist(), image_time=stamp, phase=self.mode,
                          current_pose_time=self.last_cube_stamp, pose_held=held_pose, depth_source=depth_source,
                          current_pose=pose.tolist(), action=action.tolist(), ik_target=desired.tolist(),
                          action_id=action_id, **inputs)
        if result == "wait_for_pose":
            # The bridge confirms it skipped publication. Never retry an unacknowledged send.
            if self.mit:
                self.ctrl.discard_prediction(snapshot)
            self.wait_for_pose(stamp)
            return
        if self.mit:
            self.ctrl.accept_receipt(result, action_id, target)
        if self.timed and not self.mit:
            self.start_travel = travel
            self.ramp_elapsed = min(STARTUP_SECONDS, self.ramp_elapsed+dt)
        self.last_feedback = feedback_stamp
        self.ref, self.velocity, self.steps, self.last = target, velocity, action_id, now
        self.skipped_stamp = None
        self.status = f"{self.motion} {self.mode.upper()} {self.steps} | S: MIT hold"
        if self.mode == "step":
            self.status = f"{self.motion} N {self.batch_completed+1}/{BATCH_SIZE} | S: MIT hold"
            pending = step_arrival_errors(state, desired, target, inputs["q_in"]) if batch_by_arrival else []
            if not pending:
                self.batch_completed += 1
                if self.batch_completed == BATCH_SIZE and not self.timed:
                    self.stop(f"N {self.batch_completed}/{BATCH_SIZE} complete | MIT confirmed",
                              keep_target=True)
                else:
                    self.frozen = None
                    self.velocity.fill(0.)
                    self.batch_arrival_stamp = max(stamp, state.stamp)
            elif now-self.started > 1.2:
                raise ValueError(f"N {self.batch_completed+1}/{BATCH_SIZE} 单步实测未到位（{'；'.join(pending)}）")
        return action, target, tips

    def wait_for_pose(self, stamp):
        # Keep the acknowledged position. Restart the slew from zero velocity
        # and leave the last-command deadline running while vision catches up.
        self.skipped_stamp = max(stamp, self.skipped_stamp) if self.skipped_stamp is not None else stamp
        self.velocity.fill(0.)
        self.ramp_elapsed = 0.
        self.hold_stamp = None
        self.still_samples.clear()
        self.status = "Waiting for fresh cube pose | S: MIT hold"
