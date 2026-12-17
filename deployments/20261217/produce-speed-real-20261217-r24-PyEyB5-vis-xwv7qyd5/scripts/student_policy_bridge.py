"""Route Student actions over the existing right follower and record their observed feedback."""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import select
import sys
import time
from uuid import uuid4

import numpy as np

from piper_nero_teleop.student_receipt import TIMED_ARM_GAP, TIMED_WIDTH_GAP
from student_joint_limits import check_limits
from sim.piper_fast_grasp.produce_side_limits import check_position, check_speed
from sim.piper_fast_grasp.student_trial import MAX_COMMAND_GAP


@contextmanager
def trial_log(root):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String
    root.mkdir(parents=True, exist_ok=True)
    folder = root / (datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid4().hex[:8])
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    topic = "/right/student/trial"
    try:
        writer.create_topic(rosbag2_py.TopicMetadata(id=1, name=topic, type="std_msgs/msg/String",
                                                    serialization_format="cdr"))
        def record(event, **fields):
            fields.update(event=event, monotonic=time.monotonic())
            data = serialize_message(String(data=json.dumps(fields, allow_nan=False)))
            writer.write(topic, data, time.time_ns())
            return fields["monotonic"]
        print(f"Student MCAP {folder}", file=sys.stderr, flush=True)
        yield record
    finally:
        writer.close()


class PolicyJS:
    def __init__(self, read, publish, path, record):
        self.read, self.publish, self.path, self.record = read, publish, path, record
        self.active = False
        self.paused_target = None
        self.timed = self.mit = False
        self.fast_close = False
        self.last_command = None

    def wait_mode(self, js, sent_at):
        deadline = time.monotonic()+.25
        while time.monotonic() < deadline:
            state = self.read()
            confirmed = state.js_ready if js else state.ready
            if confirmed and state.stamp >= sent_at:
                return state
            time.sleep(.003)
        raise ValueError("CAN 未确认 JS 模式" if js else "CAN 未确认 MIT 保持")

    def enter(self, profile=None, control_hz=50, phase=None):
        if phase not in ("step", "run") or profile != "mit_sysid_121443_v5" or control_hz != 200:
            raise ValueError("实验抓取必须通过 RUN 启动 200 Hz MIT")
        if self.active:
            raise ValueError("Student 已接入")
        if profile not in (None, "under2s_spatial_03", "open_first_followup", "mit_sysid_121443_v5"):
            raise ValueError("未知 Student 控制配置")
        self.timed = profile is not None
        self.mit = profile == "mit_sysid_121443_v5"
        if control_hz != 50 and not (self.mit and control_hz == 200):
            raise ValueError("策略控制频率不匹配")
        if not self.mit and self.path is None:
            from student_start_pose import StartPath
            self.path = StartPath(reserve_cube=False)
        state = self.read()
        check_limits(state.q)
        if not state.ready or max(map(abs, state.qd)) > .1:
            raise ValueError("需要静止的 MIT 保持反馈")
        self.jaw_step = .16/control_hz
        self.fast_close = self.mit and control_hz == 200 and os.environ.get("BRIAN_STUDENT_TOPCAM") in ("student", "wide", "centered")
        self.mode = "direct_mit" if self.mit else ("timed_js" if self.timed else "js")
        seed = [*state.q, state.width]
        if self.timed and self.paused_target is not None:
            # Still require the previous hold to be within tracking bounds.
            self.check_target(state, self.paused_target)
            seed[7] = self.paused_target[7]
            self.check_target(state, seed)
        self.active = True  # Also clean up if a receipt is lost after transmission.
        self.last_command = None
        sent_at = time.monotonic()
        self.publish(seed, state.stamp, state, mode=self.mode)
        self.last_command = (seed, sent_at)
        entered = self.wait_mode(not self.mit, sent_at)
        self.record("mit_started" if self.mit else "js_confirmed",
                    profile=profile, control_hz=control_hz, fast_close=self.fast_close, phase=phase, feedback=asdict(entered))
        return seed if self.timed else [*entered.q, entered.width]

    def confirmed(self, state):
        return state.ready if self.mit else state.js_ready

    def hold(self, reason="指令桥关闭", *, keep_target=False):
        if self.active:
            state = self.read()
            if keep_target:
                if not self.confirmed(state) or self.last_command is None:
                    raise ValueError("无法保留目标：缺少策略模式确认或已回执的目标")
                target, sent_at = self.last_command
                if time.monotonic()-sent_at >= .35:  # follower JS watchdog interval
                    raise ValueError("末条策略指令已过期，不能用于暂停保持")
                self.check_target(state, target)
            else:
                target = [*state.q, state.width]
            sent_at = time.monotonic()
            hold_mode = "direct_mit" if self.mit else ("timed_mit" if self.timed else "mit")
            self.publish(target, state.stamp, state, mode=hold_mode)
            held = self.wait_mode(False, sent_at)
            self.paused_target = target.copy() if self.timed and keep_target else None
            self.active = False
            self.last_command = None
            self.record("mit_confirmed", reason=reason, target=target, kept_js_target=keep_target and not self.mit,
                        kept_mit_target=keep_target and self.mit,
                        feedback=asdict(held))
            if keep_target:
                print(f"MIT 保持已确认，沿用末条七轴目标，夹爪目标 {1000*target[7]:.2f} mm，"
                      f"反馈 {1000*held.width:.2f} mm。", file=sys.stderr, flush=True)

    def check_target(self, state, target):
        target = np.asarray(target, dtype=float)
        jaw_gap = TIMED_WIDTH_GAP if self.timed else .0025
        if target.shape != (8,) or not np.isfinite(target).all():
            raise ValueError("策略目标必须包含八个有限数值")
        if self.fast_close:
            from sim.piper_fast_grasp.student_trial import jaw_gap_limit
            jaw_gap = jaw_gap_limit(target[7], state.width, fast_close=True, normal=jaw_gap)
        jaw_error = abs(target[7]-state.width)
        if jaw_error > jaw_gap:
            raise ValueError(f"策略目标超出最新反馈的小步范围，夹爪差 {jaw_error*1000:.2f} mm"
                             f"（上限 {jaw_gap*1000:.2f}）")
        if self.mit:
            check_limits(target[:7], "MIT 指令目标")
        else:
            arm_gap = TIMED_ARM_GAP if self.timed else .0125
            errors = np.abs(target[:7]-state.q)
            axis = int(np.argmax(errors))
            if errors[axis] > arm_gap:
                raise ValueError(f"策略目标超出最新反馈的小步范围：J{axis+1} 差 {errors[axis]:.4f} rad"
                                 f"（上限 {arm_gap:.4f}）")
            self.path.sweep(np.array(state.q), target[:7], state.width, target[7])

    def target(self, request):
        state = self.read()
        if not self.active or not self.confirmed(state):
            raise ValueError("策略模式丢失，禁止重发旧动作")
        if self.mit and (self.last_command is None or time.monotonic() > self.last_command[1] + MAX_COMMAND_GAP):
            raise ValueError(f"MIT 策略指令中断，间隔超过 {MAX_COMMAND_GAP*1000:.0f} ms")
        if state.joint_stamp is None or not 0 <= time.monotonic()-state.joint_stamp <= .050:
            raise ValueError("新鲜关节反馈缺失，未发送柔顺目标")
        check_speed(state.qd, "桥接实测")
        check_position(state.q, "桥接实测")
        target = list(request["target"])
        check_position(target[:7], "桥接指令")
        try:
            self.check_target(state, target)
        except ValueError as exc:
            self.record("target_rejected", reason=str(exc), feedback=asdict(state), **request)
            raise
        if self.timed and abs(target[7]-self.last_command[0][7]) > self.jaw_step+1e-8:
            raise ValueError(f"夹爪目标超过训练单周期的 {1000*self.jaw_step:.1f} mm")
        sent_at = time.monotonic()
        if self.publish(target, request["image_time"], state, mode=self.mode, running_target=True) is False:
            self.record("target_skipped", reason="视觉帧在发送前过期",
                        image_time=request["image_time"], phase=request.get("phase"),
                        action_id=request.get("action_id"))
            return "wait_for_pose"
        # publish returns only after the follower acknowledges this exact waypoint.
        self.last_command = (target, sent_at)
        ack = self.record("target_accepted", publish_started=sent_at, feedback=asdict(state), **request)
        return dict(ack=ack, action_id=request["action_id"], target=target, joint_stamp=state.joint_stamp,
                    q=state.q, qd=state.qd, width=state.width)


def return_stopped(source, output):
    """A live preview must explicitly continue each phase of the JS return."""
    print('{"homing":true}', file=output, flush=True)
    if not select.select([source], [], [], .25)[0]:
        raise TimeoutError("回位窗口未应答")
    return json.loads(next(source)) != {"op": "continue"}


def policy_pipe(read, publish, source, output, *, return_home=None):
    topcam = os.environ.get("BRIAN_STUDENT_TOPCAM")
    root = Path(__file__).resolve().parents[1]/"runs"/"produce_speed_real"
    with trial_log(root) as record:
        if topcam:
            record("topcam", variant="produce_center_r24", r24_sha256="7094610194bbe160de26687983d7744473e6d1964e992840c087baff4d393d59", r23_sha256="10db8b7cabc26203da99ec9be5784360b4f1e80568f1fcd59881d69c017e92bb", r21_sha256="6585be19c78721882d90925fa503b5cde1c03ddcdb20e97381690f2988c723b1", reference_hz=100, r20_sha256="a45fc70aa967551c01b80610f32c2bd28902954a6959d491712af947bf1cab48", directness_sha256="5c65f52ed5ba72e2eb351509f51ef6951372eeb2eed06c500a36bfa65c96b576", inference="async", efficiency_sha256="43d6e82ed8d7a8ab4eec2a93cc37dccb82d988881c2f66ab19a8238b140076ef", banana_table=True, release_model="produce_separation/r17d", release_sha256="bb43f85716d98e58aa38c3cab67f97cb8f09d8328aed666cc71a10c3ecde959f", feedback_model="produce_smooth/r12", feedback_sha256="c7ee47563bbd72d1c79213fb78d5b25ff556a68943837f8f7a3ad37bbf5d0a4f", wrist="produce_wrist/margin", wrist_sha256="b906d6dad5e880be0da388d94c3e1c173a186479eb0c04c4fb2085af2b54807c", reach_radius_m=0.55, recovery="produce_probe/policy", recovery_sha256="a5a15e509eb2494c4fa4f1757d8e1548546cf62729752fa448d18c22073858e5", range_model="produce_recovery/range", trim_model="produce_recovery/trim", empty_mode="isolated_auto_wait", banana_sha256="699730d47f3362e1e9c516984f0c9f07490be10c0a6c71f91a5a8f8c3e8f1316", policy="produce_arc65/selected", throw_axis="-Y",
                   workspace="produce_30x30_plus_y_middle", extension_xy_m=[-0.48,-0.36,0.135,0.185], scene="d435-right-20261214", control_hz=200,
                   pick_sha256="7b581a44e2ffd734b558de5e0593d4493251dedaa6307bce0fb83ccb8581852c",
                   grasp_residual_sha256="a78fabe09e656a6ff5738c7b77d13c6b4ec39d9911b7ad490027c2b80a5cd03a", swing_sha256="5a143b9d92fc94924f9770f83e53fa4c522582d4acc2a2811800d05328d79845")
        receipts = []
        policy = PolicyJS(read, publish, None, record)
        returning = False
        print("READY", file=output, flush=True)
        try:
            for line in source:
                req = json.loads(line)
                op = req["op"]
                result = None
                if op == "start":
                    if returning:
                        raise ValueError("回位尚未完成")
                    if topcam and (req.get("profile"), req.get("control_hz")) != ("mit_sysid_121443_v5", 200):
                        raise ValueError("TopCam 只接受 200 Hz MIT 直发")
                    receipts.clear()
                    result = policy.enter(req.get("profile"), req.get("control_hz", 50), req.get("phase"))
                elif op == "target":
                    result = policy.target(req)
                    if topcam and isinstance(result, dict):
                        receipts.append(result["ack"])
                elif op == "hold":
                    policy.hold(req["reason"], keep_target=req.get("keep_target") is True)
                    if len(receipts) >= 2:
                        gaps = np.diff(receipts)
                        rate = 1./float(gaps.mean())
                        p95 = float(np.percentile(gaps, 95)*1000)
                        record("target_timing", samples=len(receipts), hz=rate, p95_ms=p95)
                        print(f"TopCam 已回执 {len(receipts)} 步，平均 {rate:.1f} Hz，间隔 P95 {p95:.1f} ms",
                              file=sys.stderr, flush=True)
                elif op == "return_home":
                    if not topcam or not return_home or not policy.mit or policy.active:
                        raise ValueError("仅允许在 TopCam 本轮停止后回位")
                    returning = True
                    policy.paused_target = None
                    record("return_requested")
                    try:
                        result = return_home(lambda: return_stopped(source, output))
                    except ValueError as exc:
                        if not read().ready:
                            raise
                        print(f"回位中断：{exc}", file=sys.stderr, flush=True)
                        record("return_blocked", reason=str(exc))
                        result = False
                    record("return_finished", arrived=result)
                    if result:
                        returning = False
                        policy = PolicyJS(read, publish, None, record)
                elif op == "observe":
                    record("observation", feedback=asdict(read()), **req)
                else:
                    raise ValueError("未知策略请求")
                print(json.dumps({"ok": True, "result": result}), file=output, flush=True)
        except Exception as exc:
            record("fault", reason=str(exc))
            raise
        finally:
            try:
                policy.hold()
            except Exception as exc:
                record("hold_unconfirmed", reason=str(exc))
                raise
