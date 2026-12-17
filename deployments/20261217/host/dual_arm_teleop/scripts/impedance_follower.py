"""Opt-in launch prefix for the packaged right MIT follower. No extra CAN writer."""
import math
import stat
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from piper_nero_teleop import nero_ctrl_node as driver
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from next_nero.impedance_link import FollowerGains, READY, GRU_READY, GRU_CLEAR, CAL_READY, SOFT, gains


def check_config(node):
    if not (os.getenv('NERO_TELEOP_SCOPE') == 'right' and node.role == 'follower'
            and node.get_namespace() == '/slave_right' and node.robot_ns == 'slave_right'
            and node.teleop_ns == 'master_right' and node.arm_joint_count == 7
            and node.can_port == os.getenv('NERO_RIGHT_FOLLOWER_CAN')
            and node.follower_control_mode == 'mit_gravity' and node.follower_mit_enable_gravity
            and node.enforce_joint_limits and node.control_rate == 200
            and (node.follower_mit_kp, node.follower_mit_kd) == gains(SOFT)):
        raise RuntimeError('自适应回位仅支持右从臂 200 Hz MIT 重力补偿，起始必须为 35% 档')


class AdaptiveFollower(driver.NeroCtrlNode):
    gru = False
    calibrated = False
    _cal_fd = None

    def _init_arm(self):
        check_config(self)
        self._teleop_selected = False
        self._adaptive = FollowerGains(gru=self.gru,calibrated=self.calibrated)
        options = ['--gru'] if self.gru else []
        if self.calibrated:
            options = ['--calibrated']
        self._display_at = 0.
        self._worker = None
        self._peer, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        try:
            with child:
                if self.calibrated:
                    self._cal_fd = os.open(os.environ['BRIAN_CAL_FIFO'],os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
                    info = os.fstat(self._cal_fd)
                    if not stat.S_ISFIFO(info.st_mode) or info.st_uid != os.getuid():
                        raise RuntimeError('校准通道无效')
                self._worker = subprocess.Popen(
                    [str(ROOT/'scripts/nero_next'), 'impedance_worker', *options, str(child.fileno()), self.can_port],
                    pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL)
            self._peer.settimeout(20.)
            ready = CAL_READY if self.calibrated else (GRU_READY if self.gru else READY)
            if self._peer.recv(64) != ready:
                raise RuntimeError('NEXT 初始化失败，未使能从臂')
            self._peer.setblocking(False)
            print(('V3.1 GRU' if self.calibrated else 'V3.0 GRU' if self.gru else 'V2.1') + ' 模型及只读通道就绪。启动时 KP 35%，仅在主臂目标稳定后允许回位。', flush=True)
            super()._init_arm()
        except BaseException:
            self._close_worker()
            raise

    def _setup_ros_interfaces(self):
        super()._setup_ros_interfaces()
        self.create_subscription(String, '/slave_right/joint_cmd_mux/selected',
                                 self._selection, driver.LATCHED_HOT_QOS)

    def _selection(self, msg):
        self._teleop_selected = msg.data == '/master_right/joint_states_single'

    def _joint_command_callback(self, msg):
        # This profile never acknowledges Student probes or accepts homing.
        if not self._teleop_selected or msg.header.frame_id.startswith('student_'):
            return
        if not all(map(math.isfinite, msg.position)):
            return
        super()._joint_command_callback(msg)

    def _recovery_block(self, positions, now):
        # A valid master command and eligibility for adaptive gains are
        # separate facts. Report the same check that actually blocked recovery.
        if not self._teleop_selected:
            return '未选中右主臂指令源'
        if self._joint_command_received_at <= 0:
            return '尚未收到右主臂指令'
        if not 0 <= now-self._joint_command_received_at <= .10:
            return '右主臂指令已过期'
        if not 0 <= now-self._local_sample_received_at <= .05:
            return '主臂指令正常 · 从臂关节反馈过期'
        if (not 0 <= now-self._follower_gravity_received_at <= .10 or
                not self._message_is_fresh(self._follower_gravity_received_at)):
            return '主臂指令正常 · 从臂重力反馈未就绪'
        if not (len(positions) == len(self._current_joint_positions) ==
                len(self.arm_joint_lower_limits) == len(self.arm_joint_upper_limits) == 7):
            return '主臂指令正常 · 从臂七轴数据不完整'
        # The driver has already clamped the target to the inclusive SDK
        # range. Do not reject a legal endpoint a second time with a margin.
        limits = []
        for i, (lo, hi, q, cmd) in enumerate(zip(self.arm_joint_lower_limits,
                                                 self.arm_joint_upper_limits,
                                                 self._current_joint_positions, positions), 1):
            if not math.isfinite(q) or not math.isfinite(cmd):
                return f'主臂指令正常 · 从臂 J{i} 数据无效'
            if not lo <= q <= hi:
                limits.append(f'J{i}实测')
            if not lo <= cmd <= hi:
                limits.append(f'J{i}目标')
        if limits:
            return '主臂指令正常 · 从臂超出 SDK 限位（' + '、'.join(limits) + '）'
        return None

    def _send_follower_mit_hold(self, positions):
        now = time.monotonic()
        blocked = self._recovery_block(positions, now)
        link = self._adaptive
        self.follower_mit_kp, self.follower_mit_kd = link.tick(
            self._peer, positions, time.time_ns(), time.monotonic_ns(), blocked is None,
            disabled_reason=blocked)
        super()._send_follower_mit_hold(positions)
        if self._cal_fd is not None:
            try:
                key = os.read(self._cal_fd,128)
            except BlockingIOError:
                key = b''
            if key == b'c' and (blocked or not link.calibrate(self._peer,time.time_ns())):
                print('V3.1 未重新校准。请先等待校准提示，已锁定时不会覆盖基线。',flush=True)
        if now >= self._display_at:
            self._display_at = now+.5
            status = (f'{blocked} · 自适应回位暂停' if blocked else
                      f'主臂指令正常 · {link.reason}')
            version = 'V3.1' if link.calibrated else 'V3.0' if link.gru else 'V2.1'
            if link.confirmed:
                status += ' · 基线已锁定'
            if link.gru and not blocked and link.score is not None and link.recovery.k == SOFT:
                status += ' · GRU 允许增硬' if link.free >= GRU_CLEAR else ' · GRU 保持柔顺'
            print(f'{version} · {status} · KP {link.ratio:.1%} · KD {math.sqrt(link.ratio):.1%} · '
                  f'{link.diagnostics(time.time_ns())}', flush=True)

    def _close_worker(self):
        if self._cal_fd is not None:
            os.close(self._cal_fd)
            self._cal_fd = None
        self._peer.close()
        if self._worker is not None:
            try:
                self._worker.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                self._worker.terminate()
                try:
                    self._worker.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._worker.kill()
                    self._worker.wait()

    def destroy_node(self):
        try:
            super().destroy_node()
        finally:
            self._close_worker()


def main():
    if sys.argv[1:2] == ['--calibrated']:
        AdaptiveFollower.calibrated = True
        sys.argv.pop(1)
    elif sys.argv[1:2] == ['--gru']:
        AdaptiveFollower.gru = True
        sys.argv.pop(1)
    if len(sys.argv) < 2 or Path(sys.argv[1]).name != 'nero_ctrl_node':
        raise SystemExit('自适应回位必须由右从臂启动入口调用')
    sys.argv.pop(0)
    driver.rclpy.init()
    node = None
    try:
        node = AdaptiveFollower()
        driver.rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if driver.rclpy.ok():
            driver.rclpy.shutdown()


if __name__ == '__main__':
    main()
