"""No CAN, ROS graph, SDK construction or production socket in these tests."""
import math
import os
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from piper_nero_teleop import next_feedback as nf


Q = [0.] * 7
TAU = [.25] * 7
GAINS = [1., .12, .2, .1, .2, .2, .2]


BOUNDS = [(-3., 3.), (-1.745330, 1.745330), (-3., 3.), (-1.012291, 2.146755)] + [(-3., 3.)]*3
J4_POSE = [0., 0., 0., math.radians(125.648), 0., 0., 0.]


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.ns = 1_000_000_000
        clock = SimpleNamespace(monotonic_ns=lambda: self.ns, time_ns=lambda: self.ns)
        fake = patch.object(nf, "time", clock)
        fake.start()
        self.addCleanup(fake.stop)
        self.name = "offline_" + uuid.uuid4().hex
        self.bridge = nf.FeedbackBridge(self.name, GAINS, BOUNDS)
        self.addCleanup(self.bridge.close)
        self.peer = self.connect()
        self.bridge.poll(Q, Q, True)
        self.assertEqual(self.peer.recv(16), b"OK")

    def connect(self):
        peer = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(peer.close)
        peer.settimeout(.2)
        peer.connect(nf.address(self.name))
        return peer

    def tick(self, key=b"-", *, leader=Q, follower=Q, q=Q, tau=TAU, age=0, valid=True):
        self.ns += nf.PERIOD_NS
        self.peer.sendall(nf.SAMPLE.pack(key, self.ns-age, *q, *tau))
        result = self.bridge.poll(leader, follower, valid)
        reply = self.peer.recv(16)
        self.status, self.masks = reply[:-2], reply[-2:]
        return result

    def arm(self):
        for _ in range(33):
            self.assertIsNone(self.tick())
        self.assertEqual(self.status, b"READY")
        result = self.tick(b"b")
        self.assertAlmostEqual(result[0], .02)
        for _ in range(51):
            result = self.tick()
        self.assertEqual(result, (1., (.125,)*7))
        self.assertEqual(self.status, b"B")

    def test_b_returns_half_of_observed_peaks_without_double_scaling(self):
        self.arm()
        peaks = [9.76, -5.31, 3., -4.66, 1.09, -.25, 1.21]
        for _ in range(60):
            result = self.tick(tau=peaks)
        for actual, expected in zip(result[1], peaks):
            self.assertAlmostEqual(actual, .5*expected, places=5)
        # A low-mode key must not change gain while B is active.
        self.tick(b"l", tau=peaks)
        self.assertEqual(self.status, b"B")

    def test_half_caps_and_limited_rise_no_holding_after_release(self):
        rise = nf.half_feedback([16.]*7, Q, .005)
        for actual, cap in zip(rise, nf.HALF_LIMITS_NM):
            self.assertAlmostEqual(actual, cap*.05)
        self.assertEqual(nf.half_feedback(Q, rise, .005), tuple(Q))
        reverse = nf.half_feedback([-16.]*7, rise, .005)
        self.assertEqual(reverse, tuple(-x for x in rise))
        self.arm()
        for _ in range(60):
            result = self.tick(tau=[16.]*7)
        self.assertEqual(result[1], nf.HALF_LIMITS_NM)
        self.assertEqual(self.status, b"CAP")
        for _ in range(25):
            self.tick(tau=Q)
        self.assertEqual(self.status, b"B")

    def test_j4_at_observed_angle_warns_and_allows_b(self):
        follower = [0., 0., 0., math.radians(122.741), 0., 0., 0.]
        pose = dict(leader=J4_POSE, follower=follower, q=follower)
        self.assertIsNone(self.tick(b"b", **pose))
        for _ in range(35):
            self.tick(**pose)
        self.assertEqual((self.status, self.masks), (b"READY", bytes((8, 0))))
        self.tick(b"b", **pose)
        for _ in range(55):
            result = self.tick(**pose)
        self.assertEqual(self.status, b"B")
        self.assertEqual(result, (1., (.125,)*7))
        self.assertIsNone(self.tick(valid=False, **pose))
        self.assertFalse(self.bridge.active)

    def test_warning_keeps_previous_low_profile(self):
        for _ in range(35):
            self.tick(leader=J4_POSE)
        self.tick(b"l", leader=J4_POSE)
        for _ in range(57):
            result = self.tick(leader=J4_POSE, tau=[2.]*7)
        self.assertEqual(self.status, b"L")
        for actual, gain in zip(result[1], GAINS):
            self.assertAlmostEqual(actual, min(.35, gain*2.), places=6)

    def test_crossing_sdk_range_changes_only_warning(self):
        self.arm()
        follower = [0., -1.76, 0., 2.18, 0., 0., 0.]
        before = self.tick()
        result = self.tick(leader=J4_POSE, follower=follower, q=follower)
        self.assertEqual((self.status, self.masks), (b"B", bytes((8, 10))))
        self.assertEqual(result, before)
        self.assertEqual(self.tick(), before)
        self.assertEqual((self.status, self.masks), (b"B", bytes(2)))

    def test_explicit_switch_ramps_original_and_disconnect(self):
        self.assertIsNone(self.tick(b"b"))
        self.arm()
        self.assertGreater(self.tick(b"a")[0], 0.)
        for _ in range(16):
            result = self.tick()
        self.assertIsNone(result)
        self.assertEqual(self.bridge.weight, 0.)
        self.arm()
        self.peer.close()
        for _ in range(16):
            self.ns += nf.PERIOD_NS
            self.bridge.poll(Q, Q, True)
        self.assertEqual(self.bridge.weight, 0.)
        self.assertFalse(self.bridge.active)

    def test_new_press_required_after_silence(self):
        self.arm()
        self.ns += nf.TIMEOUT_NS+1
        self.bridge.poll(Q, Q, True)
        self.assertFalse(self.bridge.active)
        for _ in range(50):
            result = self.tick()
        self.assertIsNone(result)
        self.assertEqual(self.status, b"READY")

    def test_motion_and_source_mismatch_refuse_b(self):
        for i in range(44):
            self.assertIsNone(self.tick(b"b", leader=[.02*i]*7))
        self.assertEqual(self.status, b"A")
        self.assertIsNone(self.tick(b"b", q=[.3]*7))
        self.assertEqual(self.status, b"WAIT")

    def test_bad_data_disarms_without_reactivation(self):
        for bad in (dict(age=1), dict(age=-1), dict(age=60_000_000), dict(q=[1.]*7),
                    dict(tau=[float("nan")]*7), dict(leader=[float("nan")]*7),
                    dict(tau=[99.]*7), dict(key=b"?")):
            with self.subTest(bad=bad):
                self.arm()
                self.tick(**bad)
                self.assertFalse(self.bridge.active)
                self.assertEqual(self.status, b"BA")
                for _ in range(18):
                    self.tick()
        self.arm()
        self.assertIsNone(self.tick(valid=False))
        self.assertEqual(self.status, b"WAIT")

    def test_warmup_malformed_and_duplicate_panel(self):
        self.arm()
        other = self.connect()
        for _ in range(12):
            self.tick()
        self.assertEqual(other.recv(16), b"")
        self.assertEqual(self.status, b"B")
        self.peer.sendall(b"A")
        self.bridge.poll(Q, Q, True)
        self.assertEqual(self.peer.recv(16), b"BA" + bytes(2))
        self.peer.sendall(b"bad")
        self.bridge.poll(Q, Q, True)
        self.assertIsNone(self.bridge.peer)
        self.assertFalse(self.bridge.active)


class LeaderTest(unittest.TestCase):
    def setUp(self):
        from piper_nero_teleop.nero_ctrl_node import NeroCtrlNode
        self.ctrl = NeroCtrlNode
        self.leader = SimpleNamespace(
            role="leader", teleop_ns="master_right", robot_ns="slave_right",
            follower_control_mode="mit_gravity", arm_joint_count=7,
            mit_enable_tor=True, mit_enable_gravity=True, gravity_mix_mode="additive",
            mit_torque_feedback_sign=[-1.]*7, mit_torque_scale=GAINS,
            mit_max_torque_abs=[18.]*7,
            arm_joint_lower_limits=[-1.]*7, arm_joint_upper_limits=[1.]*7,
        )

    def test_right_mit_only(self):
        interface = "offline_" + uuid.uuid4().hex
        with patch.dict(os.environ, NERO_TELEOP_SCOPE="right", NERO_RIGHT_FOLLOWER_CAN=interface):
            bridge = self.ctrl._open_next_feedback(self.leader)
            self.assertIsNotNone(bridge)
            bridge.close()
            for param, value in (("role", "follower"), ("follower_control_mode", "js"),
                                 ("robot_ns", "slave_left"), ("gravity_mix_mode", "legacy_diff"),
                                 ("mit_enable_tor", False), ("mit_enable_gravity", False)):
                with patch.object(self.leader, param, value):
                    self.assertIsNone(self.ctrl._open_next_feedback(self.leader))

    def test_no_feedback_preserves_only_gravity_feedforward(self):
        self.leader.mit_enable_tor = False
        self.leader.gravity_mix_mode = "gravity_only"
        gravity = [0., 2., -3., 4., -1., .5, -.2]
        with patch.dict(os.environ, NERO_TELEOP_SCOPE="right", NERO_RIGHT_FOLLOWER_CAN="offline"):
            self.assertIsNone(self.ctrl._open_next_feedback(self.leader))
        for effort in (-8., 0., 8.):
            for blend in (None, (1., TAU)):
                self.assertEqual(self.ctrl._leader_feedforward(
                    self.leader, [effort]*7, gravity, 1., blend), gravity)

    def test_signed_single_gravity_gain_limit_and_gate(self):
        def apply(blend=None, scale=1.):
            return self.ctrl._leader_feedforward(self.leader, [3.]*7, [2.]*7, scale, blend)
        original = apply()
        self.assertEqual(original, [2.-g for g in self.leader.mit_torque_scale])
        blend = (1., [0.4]*7)
        new = apply(blend)
        self.assertEqual(new, [1.6]*7)
        self.assertEqual(apply((1., Q)), [2.]*7)
        self.assertEqual(apply(blend, 0.), [2.]*7)
        self.assertAlmostEqual(apply((.5, blend[1]))[1], (new[1]+original[1])*.5)
        self.leader.mit_max_torque_abs[4] = 1.
        self.assertEqual(apply(blend)[4], 1.)
        self.leader.mit_enable_tor = False
        self.assertEqual(apply(blend), apply())

    def test_control_step_only_replaces_feedback_on_fresh_data(self):
        node = self.leader
        calls = []
        valid_inputs = []
        def poll(leader, follower, valid):
            valid_inputs.append(valid)
            return (1., Q) if valid else None
        node._next_feedback = SimpleNamespace(poll=poll)
        node.agx_arm = SimpleNamespace(move_mit=lambda **kwargs: calls.append(kwargs))
        node.gripper = None
        node._check_can_control = lambda: True
        node._snapshot_local_state = lambda: (Q, Q, 0., 0., None, Q, 0.)
        node._follower_feedback_lock = threading.Lock()
        node._follower_positions = Q
        node._follower_efforts = [3.]*7
        node._follower_gravity_efforts = [2.]*7
        node._follower_gripper_opening = node._follower_gripper_force = 0.
        node._follower_gripper_force_received_at = 0.
        node._robot_feedback_scale = lambda: 1.
        node._message_is_fresh = lambda stamp: stamp > 0.
        node._follower_to_master_gripper_opening = lambda x: x
        node._compute_leader_joint_command = lambda pos: (pos, [4.]*7, [1.]*7)
        node._leader_feedforward = lambda *args: self.ctrl._leader_feedforward(node, *args)
        node._remember_leader_mit_command = lambda *args: None
        node._local_sample_received_at = time.monotonic()
        node._follower_received_at = node._follower_gravity_received_at = time.monotonic()
        self.ctrl._leader_control_step(node)
        node._local_sample_received_at -= 1.
        self.ctrl._leader_control_step(node)
        self.assertEqual(valid_inputs, [True, False])
        self.assertEqual([c["t_ff"] for c in calls[:7]], [2.]*7)
        self.assertEqual([c["t_ff"] for c in calls[7:]], [2.-g for g in node.mit_torque_scale])
        self.assertEqual([c["kp"] for c in calls], [4.]*14)
        node._local_sample_received_at = time.monotonic()
        node._follower_positions = [0., -1.01, 0., 1.01, 0., 0., 0.]
        self.ctrl._leader_control_step(node)
        self.assertTrue(valid_inputs[-1])
        self.assertEqual([c["t_ff"] for c in calls[14:]], [2.]*7)

    def test_native_mit_target_and_impedance_still_obey_limits(self):
        node = self.leader
        node.mit_enable_pos = True
        node.mit_kp, node.mit_kd = [4.]*7, [.2]*7
        node.get_logger = lambda: SimpleNamespace(warn=lambda *args, **kw: None)
        node.arm_joint_lower_limits, node.arm_joint_upper_limits = zip(*BOUNDS)
        target, kp, kd = self.ctrl._compute_leader_joint_command(node, J4_POSE)
        self.assertAlmostEqual(target[3], 2.146755)
        self.assertEqual(kp, [4., 4., 4., 0., 4., 4., 4.])
        self.assertEqual(kd, node.mit_kd)
