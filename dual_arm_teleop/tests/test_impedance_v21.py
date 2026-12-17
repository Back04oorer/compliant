"""Offline only. Fake clocks, packets and launch commands. No CAN or ROS node."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from next_nero.impedance_link import FollowerGains, KP, KD, PERIOD_NS, SAMPLE, SOFT, gains


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.link = FollowerGains()
        self.rx, self.tx = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.addCleanup(self.rx.close)
        self.addCleanup(self.tx.close)
        self.rx.setblocking(False)
        self.now = 100*PERIOD_NS
        self.zero = np.zeros(7)
        self.axis = np.eye(7)[0]

    def sample(self, err, torque, count=1, cmd=0.):
        ratios = []
        for _ in range(count):
            self.tx.send(SAMPLE.pack(self.now, *(self.axis*(err+cmd)), *(self.axis*cmd),
                                     *(self.axis*torque)))
            for _ in range(2):
                self.link.tick(self.rx, self.axis*cmd, self.now, self.now, True)
                ratios.append(self.link.ratio)
                self.now += PERIOD_NS//2
        return np.array(ratios)

    def boost(self):
        self.sample(0, 0, 80)
        self.assertTrue((self.sample(.03, .25, 50) == SOFT).all())
        ramp = self.sample(.02, .1, 145)
        self.assertLessEqual(abs(np.diff(ramp)).max(), .010001)
        self.assertEqual(self.link.ratio, 1.)

    def test_gain_bounds(self):
        self.assertEqual(gains(SOFT), ([2.8]*4+[2.1, 1.75, 1.05],
                                       [.473]*3+[.414, .296, .237, .177]))
        self.assertEqual(gains(1.), (list(KP), list(KD)))
        for x in (-1., 1.01, np.nan):
            with self.assertRaises(ValueError):
                gains(x)

    def test_single_release_and_rearm(self):
        self.boost()
        self.sample(.02,.1,200)
        for i, err in enumerate(np.linspace(.02, .01, 500)):
            self.assertTrue((self.sample(err,.1+.13*(i%2)) == SOFT).all())
        self.sample(.03,.25,50)
        self.assertEqual(self.sample(.02,.1,160).max(),1.)

    def rapid_return(self):
        self.sample(0, 0, 80)
        self.sample(.1, .4, 50)
        self.sample(.09, .1, 9)
        # NEXT transient while the measured error is falling rapidly.
        self.sample(.078, .9)
        self.assertIsNotNone(self.link.recovery.retry_error)
        self.assertIn('重新观察', self.link.diagnostics(self.now))

    def test_fast_return_requires_fresh_quiet_window(self):
        self.rapid_return()
        self.assertTrue((self.sample(.035, .1, 53) == SOFT).all())
        self.assertEqual(self.sample(.035, .1, 55).max(), 1.)
        self.assertIn('开始增硬', self.link.diagnostics(self.now))
        self.assertTrue((self.sample(.035, .9, 3) < 1.).all())

    def test_transient_does_not_authorize_stall_repush_or_noise(self):
        for mode in ('stall', 'partial', 'repush', 'noise', 'target', 'drop'):
            with self.subTest(mode=mode):
                self.link = FollowerGains()
                self.rapid_return()
                if mode == 'drop':
                    self.now += PERIOD_NS
                err = {'stall': .078, 'partial': .063}.get(mode, .035)
                observed = []
                for i in range(170):
                    if mode == 'repush' and i == 20:
                        err = .081
                    torque = .9 if mode == 'noise' and i % 2 else .1
                    observed.extend(self.sample(err, torque, cmd=.005 if mode=='target' else 0.))
                self.assertEqual(max(observed), SOFT)

    def observe_return(self):
        self.link = FollowerGains()
        self.sample(0, 0, 80)
        self.sample(.03, .25, 50)
        self.sample(.02, .1, 9)
        self.assertIsNotNone(self.link.recovery.start)

    def test_soft_observation_tolerates_brief_reversal_near_deadline(self):
        for frames in (1, 2):
            self.observe_return()
            self.sample(.02, .1, 49)
            self.assertTrue((self.sample(.021, .1, frames) == SOFT).all())
            self.assertTrue((self.sample(.02, .1, 5) == SOFT).all())
            self.assertEqual(max(self.sample(.02, .1, 60)), 1.)
            self.assertIn('开始增硬', self.link.diagnostics(self.now))

    def test_one_low_sample_cannot_create_false_minimum(self):
        self.observe_return()
        self.sample(.019, .1)
        self.assertEqual(max(self.sample(.02, .1, 115)), 1.)

    def test_large_reversal_after_a_single_low_frame_is_immediate(self):
        self.observe_return()
        self.sample(.015, .1)
        self.sample(.019, .1)
        self.assertIsNone(self.link.recovery.start)
        self.assertIn('再次外偏', self.link.diagnostics(self.now))

    def test_repush_and_active_exit(self):
        for err, torque, frames in ((.021, .1, 3), (.023, .1, 1), (.021, .7, 1)):
            self.observe_return()
            self.sample(.02, .1, 49)
            self.assertTrue((self.sample(err, torque, frames) == SOFT).all())
            self.assertIsNone(self.link.recovery.start)
            self.assertIn('再次外偏', self.link.diagnostics(self.now))
        self.link = FollowerGains()
        self.boost()
        self.assertLess(self.sample(.0205, .1)[0], 1.)
        self.assertIsNone(self.link.recovery.start)

    def test_fast_return_rebound_restarts_full_observation(self):
        self.rapid_return()
        self.sample(.035, .1, 10)
        self.sample(.0358, .9)
        self.assertEqual(self.link.recovery.quiet_until-self.link.recovery.tick, 50)
        self.assertTrue((self.sample(.035, .1, 53)==SOFT).all())
        self.assertEqual(max(self.sample(.035, .1, 60)), 1.)

    def interrupt_ramp(self):
        self.observe_return()
        self.sample(.02, .1, 65)
        self.link.diagnostics(self.now)
        old = self.link.ratio
        self.assertGreater(old, SOFT)
        self.assertLess(self.sample(.019, .9)[0], old)
        self.assertEqual(self.link.reason, '降档复核')
        self.assertIn('峰值 0.800 N·m', self.link.diagnostics(self.now))

    def test_exit_sample_is_logged_before_reset(self):
        self.boost()
        self.link.diagnostics(self.now)
        self.assertLess(self.sample(.02, .9)[0], 1.)
        report = self.link.diagnostics(self.now)
        self.assertIn('峰值 0.800 N·m', report)
        self.assertIn('残差突变（30 ms 变化 0.800 N·m）', report)
        self.assertIsNone(self.link.recovery.recheck_since)
        self.sample(.02, .9)
        self.assertIn('峰值 0.000 N·m', self.link.diagnostics(self.now))

    def test_one_fresh_ramp_after_return_and_quiet(self):
        self.interrupt_ramp()
        self.assertTrue((np.diff(self.sample(.014, .1, 52)) <= 0.).all())
        self.assertEqual(self.link.ratio, SOFT)
        self.sample(.014, .1, 15)
        self.assertGreater(self.link.ratio, SOFT)
        self.assertIn('重新增硬', self.link.diagnostics(self.now))
        self.sample(.013, .9)
        self.assertIsNone(self.link.recovery.recheck_since)
        self.assertTrue((np.diff(self.sample(.009, .1, 140)) <= 0.).all())

    def test_recheck_cancel_or_expire(self):
        for mode in ('stall', 'partial', 'outward', 'target', 'gap', 'noise',
                     'load', 'drift', 'invalid'):
            with self.subTest(mode=mode):
                self.interrupt_ramp()
                if mode == 'gap':
                    self.now += PERIOD_NS
                if mode == 'invalid':
                    self.sample(.014, np.nan)
                ratios = []
                for i in range(130):
                    err = {'stall': .019, 'partial': .018}.get(mode, .014)
                    if mode == 'outward' and i >= 12:
                        err += .0005
                    torque = {'noise': .9 if i % 2 else .1, 'load': .9,
                              'drift': -.25 + .006*i*2}.get(mode, .1)
                    ratios.extend(self.sample(err, torque, cmd=.002 if mode=='target' else 0.))
                self.assertTrue((np.diff(ratios) <= 0.).all())
                self.assertIsNone(self.link.recovery.recheck_since)
                self.assertEqual(self.link.ratio, SOFT)

    def test_no_recheck_without_inward_speed(self):
        for err in (.02, .0199, .0202):
            self.observe_return()
            self.sample(.02, .1, 65)
            old = self.link.ratio
            self.assertLess(self.sample(err, .9)[0], old)
            self.assertIsNone(self.link.recovery.recheck_since)

    def test_reset_reasons_are_distinct(self):
        self.sample(0, 0, 60)
        for lag, cmd, expected in ((4*PERIOD_NS, 0., '数据超时'), (0, .002, '目标不一致')):
            self.tx.send(SAMPLE.pack(self.now-lag, *self.zero, *(cmd*self.axis), *self.zero))
            self.link.tick(self.rx, self.zero, self.now, self.now, True)
            self.assertIn(expected, self.link.diagnostics(self.now))
            self.now += PERIOD_NS

    def test_moving_target(self):
        self.boost()
        for i in range(50):
            self.sample(.02,.1,cmd=.002*(i+1))
        self.assertEqual(self.link.ratio, SOFT)

    def test_stale_disabled_malformed_or_disconnect(self):
        for mode in ('stale', 'silence', 'disabled', 'nan', 'size', 'wrong_cmd', 'gap', 'eof'):
            with self.subTest(mode=mode):
                self.link = FollowerGains()
                self.boost()
                stamp = self.now-50_000_000 if mode == 'stale' else self.now
                if mode == 'eof':
                    self.tx.close()
                elif mode == 'size':
                    self.tx.send(b'bad')
                elif mode != 'silence':
                    if mode == 'gap':
                        stamp = self.now = self.now+PERIOD_NS
                    self.tx.send(SAMPLE.pack(stamp, *self.zero, *(self.axis*(mode=='wrong_cmd')),
                                             *([np.nan if mode=='nan' else .12]*7)))
                for t in range(45):
                    self.link.tick(self.rx,self.zero,self.now,self.now,mode!='disabled')
                    if t == 0 and mode != 'silence':
                        self.assertLess(self.link.ratio,1.)
                    self.now += PERIOD_NS//2
                self.assertEqual(self.link.ratio,SOFT)


class MenuTest(unittest.TestCase):
    def test_route_and_offline_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            work=base/'dual_arm_teleop'
            (work/'scripts').mkdir(parents=True)
            package=base/'outputs/topcam_fp_student_20261214_100hz/dual_arm_teleop'
            (package/'scripts/env').mkdir(parents=True)
            (package/'install').mkdir()
            (package/'install/local_setup.bash').touch()
            for name in ('use_teleop.sh','run_teleop_dual.sh'):
                shutil.copy2(ROOT/'dual_arm_teleop/scripts'/name,package/'scripts'/name)
            (package/'scripts/dual_can.py').write_text(
                'import sys\nassert sys.argv[1:] == ["follower","--require-up"]\n')
            (package/'scripts/env/pure_teleop_env.sh').write_text(
                'export NERO_RIGHT_LEADER_CAN=test_l NERO_RIGHT_FOLLOWER_CAN=test_f\n'
                'ros2() { printf "%s\\n" "$@"; }\n')
            (work/'scripts/impedance_follower.py').touch()
            (package/'teleop').touch(mode=0o755)
            (package.parent/'topcam.sha256').write_text(hashlib.sha256(b'').hexdigest()+'  dual_arm_teleop/teleop\n')
            shutil.copy2(ROOT/'tui',base/'tui')
            shutil.copy2(ROOT/'dual_arm_teleop/teleop',work/'teleop')
            env={'HOME':tmp,'PATH':'/usr/bin:/bin'}
            def launch(*args):
                return subprocess.run([work/'teleop',*args],env=env,capture_output=True,text=True)
            self.assertEqual(launch('follower-v21','--require-up').returncode,2)
            self.assertEqual(launch('right','follower-v21').returncode,2)
            result=launch('right','follower-v21','--require-up')
            self.assertEqual(result.returncode,0,result.stderr)
            for arg in ('role:=follower','control_sched_policy:=off','--launch-prefix','^nero_ctrl_node$',
                        'follower_mit_enable_gravity:=true','follower_control_mode:=mit_gravity',
                        'follower_mit_kp:=[2.8, 2.8, 2.8, 2.8, 2.1, 1.75, 1.05]'):
                self.assertIn(arg,result.stdout.splitlines())
            gru = launch('right','follower-v30','--require-up')
            self.assertEqual(gru.returncode, 0, gru.stderr)
            self.assertIn('impedance_follower.py --gru', gru.stdout)
            self.assertNotIn('--gru',result.stdout)
            fifo=base/'cal'
            os.mkfifo(fifo)
            env['BRIAN_CAL_FIFO']=str(fifo)
            cal=launch('right','follower-v31','--require-up')
            self.assertEqual(cal.returncode,0,cal.stderr)
            self.assertIn('impedance_follower.py --calibrated',cal.stdout)
            self.assertIn('follower_mit_kp:=[2.8, 2.8, 2.8, 2.8, 2.1, 1.75, 1.05]',gru.stdout)
            self.assertNotIn('--launch-prefix',launch('right','follower-35','--require-up').stdout)
            with (base/'.cache/agilx-teleop/follower.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertIn('已被占用',launch('right','follower-v21','--require-up').stderr)
            (work/'teleop').write_text('#!/bin/sh\necho "$*" > calls\n')
            import pexpect
            with pexpect.spawn(str(base/'tui'),env=env,encoding='utf-8',timeout=6) as menu:
                menu.expect_exact('选择 >')
                menu.sendline('3')
                menu.expect_exact('V2.1 自适应回位')
                menu.expect_exact('选择 >')
                menu.sendline('7')
                menu.expect_exact('right follower 已退出')
                menu.expect_exact('选择 >')
                menu.sendline('q')
                menu.expect(pexpect.EOF)
            self.assertEqual((work/'calls').read_text().strip(),'right follower-v21 --require-up')


class PackagedDriverTest(unittest.TestCase):
    def test_master_state_is_independent_of_recovery(self):
        sys.path.insert(0, str(ROOT/'dual_arm_teleop/scripts'))
        from impedance_follower import AdaptiveFollower
        node = object.__new__(AdaptiveFollower)
        node._teleop_selected = True
        node._joint_command_received_at = node._local_sample_received_at = 10.
        node._follower_gravity_received_at = 10.
        node._message_is_fresh = lambda t: True
        node.arm_joint_lower_limits = [-1.]*7
        node.arm_joint_upper_limits = [1.]*7
        node._current_joint_positions = [0.]*7
        target = [0.]*7
        self.assertIsNone(node._recovery_block(target, 10.01))
        for name, val, reason in (
                ('_teleop_selected', False, '未选中右主臂指令源'),
                ('_joint_command_received_at', 0., '尚未收到右主臂指令'),
                ('_joint_command_received_at', 9.8, '右主臂指令已过期'),
                ('_local_sample_received_at', 9.95, '主臂指令正常 · 从臂关节反馈过期'),
                ('_follower_gravity_received_at', 9.8, '主臂指令正常 · 从臂重力反馈未就绪'),
                ('_message_is_fresh', lambda t: False, '主臂指令正常 · 从臂重力反馈未就绪')):
            previous = getattr(node, name)
            setattr(node, name, val)
            self.assertEqual(node._recovery_block(target, 10.01), reason)
            setattr(node, name, previous)
        # The upper and lower SDK endpoints and the former 0.02 rad
        # exclusion band must all pass the positional check.
        for value in (-1., -.999, -.98, .98, .999, 1.):
            with self.subTest(value=value):
                node._current_joint_positions = [value]*7
                self.assertIsNone(node._recovery_block([-value]*7, 10.01))
        node._current_joint_positions = [0.]*7
        node._current_joint_positions[1] = -1.00001
        target[3], target[6] = 1.00001, 1.1
        reason = node._recovery_block(target, 10.01)
        self.assertIn('主臂指令正常', reason)
        self.assertIn('J2实测、J4目标、J7目标', reason)
        from unittest.mock import Mock
        link, peer = FollowerGains(), Mock()
        peer.recv.side_effect = BlockingIOError
        link.ratio = .8
        link.tick(peer, target, 1, 1, False, disabled_reason=reason)
        self.assertAlmostEqual(link.ratio, .78)
        self.assertIn(reason, link.diagnostics(1))

    def test_j4_clamped_target_and_actual_overtravel(self):
        sys.path.insert(0, str(ROOT/'dual_arm_teleop/scripts'))
        from impedance_follower import AdaptiveFollower
        node = object.__new__(AdaptiveFollower)
        node._teleop_selected = True
        node._joint_command_received_at = node._local_sample_received_at = 10.
        node._follower_gravity_received_at = 10.
        node._message_is_fresh = lambda t: True
        node.enforce_joint_limits = True
        node.arm_joint_lower_limits = [-1.]*7
        node.arm_joint_upper_limits = [1.]*7
        node.arm_joint_upper_limits[3] = 2.146755
        node._current_joint_positions = [0.]*7
        raw = [0.]*7
        raw[3] = np.deg2rad(125.)
        target = node._apply_joint_limits(raw)
        self.assertEqual(target[3], 2.146755)
        node._current_joint_positions[3] = np.deg2rad(122.75)
        self.assertIsNone(node._recovery_block(target, 10.01))
        self.assertIn('J4目标', node._recovery_block(raw, 10.01))
        node._current_joint_positions[3] = np.deg2rad(124.44)
        reason = node._recovery_block(target, 10.01)
        self.assertIn('超出 SDK 限位（J4实测）', reason)
        for invalid in (np.nan, np.inf):
            node._current_joint_positions[3] = invalid
            self.assertIn('数据无效', node._recovery_block(target, 10.01))

    def test_only_gains_change_in_packaged_send(self):
        # Invoke the installed send function on a stand-in, never init a ROS node.
        import time
        from unittest.mock import Mock
        from types import SimpleNamespace
        sys.path.insert(0, str(ROOT/'dual_arm_teleop/scripts'))
        import impedance_follower as v
        fake = object.__new__(v.AdaptiveFollower)
        fake._adaptive = FollowerGains()
        fake._adaptive.ratio = .8
        fake._teleop_selected = True
        fake._display_at = float('inf')
        fake._peer = Mock()
        fake._peer.recv.side_effect = BlockingIOError
        fake._joint_command_received_at = fake._local_sample_received_at = time.monotonic()
        fake._follower_gravity_received_at = time.monotonic()
        fake._message_is_fresh = lambda t: True
        fake.arm_joint_count = 7
        fake.arm_joint_lower_limits = [-1.]*7
        fake.arm_joint_upper_limits = [1.]*7
        fake._current_joint_positions = [0.]*7
        fake.agx_arm = Mock()
        fake._follower_gravity_feedforward = lambda: list(range(7))
        fake._maybe_log_follower_gravity_debug = Mock()
        fake._send_follower_mit_hold([.1]*7)
        self.assertEqual(fake.agx_arm.move_mit.call_count, 7)
        kp, kd = gains(.78)
        for i, call in enumerate(fake.agx_arm.move_mit.call_args_list):
            self.assertEqual(call.kwargs, dict(joint_index=i+1, p_des=.1, v_des=0.,
                                               kp=kp[i], kd=kd[i], t_ff=i))
        fake._joint_command_callback(SimpleNamespace(header=SimpleNamespace(frame_id='student_probe_1')))
        fake._selection(SimpleNamespace(data='/slave_right/vla_joint_cmd'))
        self.assertFalse(fake._teleop_selected)
        fake._joint_command_callback(SimpleNamespace(header=SimpleNamespace(frame_id='')))
