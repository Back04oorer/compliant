import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import pexpect
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dual_can
from pure_teleop.internal.can_setup import CanLink


def install_driver(base, body):
    package = base / "outputs/topcam_fp_student_20261214_100hz"
    driver = package / "dual_arm_teleop/teleop"
    driver.parent.mkdir(parents=True)
    driver.write_text(body)
    driver.chmod(0o755)
    (package / "topcam.sha256").write_text(
        f"{hashlib.sha256(driver.read_bytes()).hexdigest()}  dual_arm_teleop/teleop\n")


class TuiMenuTest(unittest.TestCase):
    def test_leader_started_without_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            node = proc / "123"
            node.mkdir()
            (node / "comm").write_text("nero_ctrl_node\n")
            (node / "cmdline").write_bytes(b"nero_ctrl_node\0-r\0__ns:=/slave_right\0")
            self.assertFalse(dual_can.right_leader_running(proc))
            (node / "cmdline").write_bytes(b"nero_ctrl_node\0-r\0__ns:=/master_right\0")
            self.assertTrue(dual_can.right_leader_running(proc))

    def test_feedback_panel_does_not_launch_a_second_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "dual_arm_teleop").mkdir()
            (base / "scripts").mkdir()
            shutil.copy2(ROOT.parent / "tui", base / "tui")
            panel = base / "scripts/nero_next"
            panel.write_text('#!/bin/sh\necho "panel $*"\n')
            panel.chmod(0o755)
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=tmp)) as menu:
                for key in ("2", "2"):
                    menu.expect_exact("选择 >")
                    menu.sendline(key)
                menu.expect_exact("panel feedback")
                menu.expect_exact("选择 >")
                menu.sendline("q")
                menu.expect(pexpect.EOF)

    def test_menu_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            shutil.copy2(ROOT.parent / "tui", base / "tui")
            work = base / "dual_arm_teleop"
            work.mkdir()
            stub = work / "teleop"
            stub.write_text('#!/bin/sh\necho "$*" >> calls\necho "driver $*"\n')
            stub.chmod(0o755)
            install_driver(base, stub.read_text())
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=tmp)) as menu:
                for choice in ("1", "2", "0", "1", "3"):
                    menu.expect_exact("选择 >")
                    menu.sendline(choice)
                menu.expect_exact("driver right follower --require-up")
                menu.expect_exact("right follower 已退出")
                menu.expect_exact("选择 >")
                menu.sendline("q")
                menu.expect(pexpect.EOF)
            self.assertEqual((work / "calls").read_text().splitlines(),
                             ["right activate", "right leader-no-feedback --require-up",
                              "right leader --require-up", "right follower --require-up"])

    def test_right_leader_feedback_modes(self):
        # Exercise the preset and launch argument builder without CAN or ROS.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "scripts/env").mkdir(parents=True)
            (base / "install").mkdir()
            (base / "install/local_setup.bash").touch()
            for name in ("teleop", "scripts/use_teleop.sh", "scripts/run_teleop_dual.sh"):
                shutil.copy2(ROOT / name, base / name)
            (base / "scripts/dual_can.py").write_text(
                'import sys\nassert sys.argv[1:] == ["leader", "--require-up"]\n')
            (base / "scripts/env/pure_teleop_env.sh").write_text(
                'export NERO_RIGHT_LEADER_CAN=test_l NERO_RIGHT_FOLLOWER_CAN=test_f\n'
                'python3() { cat >/dev/null; }\n'
                'ros2() { printf "%s\\n" "$@"; }\n')

            def launch(*args):
                return subprocess.run([base / "teleop", *args, "--require-up"], text=True,
                                      capture_output=True, env={"HOME": tmp, "PATH": "/usr/bin:/bin"})

            self.assertEqual(launch("leader-no-feedback").returncode, 2)
            for mode, torque, mix in (("leader-no-feedback", "false", "gravity_only"),
                                      ("leader", "true", "additive")):
                result = launch("right", mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()
                self.assertIn("teleop.launch.py", args)
                for arg in ("role:=leader", "master_slave_enable:=true", "mit_enable_pos:=true",
                            "mit_enable_gravity:=true", "follower_control_mode:=mit_gravity",
                            "enable_gripper:=true", "enable_gripper_haptic:=false",
                            f"mit_enable_tor:={torque}", f"gravity_mix_mode:={mix}"):
                    self.assertIn(arg, args)
            with (base / ".cache/agilx-teleop/right.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for mode in ("leader", "leader-no-feedback"):
                    result = launch("right", mode)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("右主臂已被占用", result.stderr)

    def test_soft_follower_uses_packaged_driver_and_shared_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / "dual_arm_teleop"
            work.mkdir()
            shutil.copy2(ROOT / "teleop", work / "teleop")
            install_driver(base, "#!/bin/sh\nexit 1\n")
            package = base / "outputs/topcam_fp_student_20261214_100hz/dual_arm_teleop"
            (package / "scripts/env").mkdir(parents=True)
            (package / "install").mkdir()
            (package / "install/local_setup.bash").touch()
            for name in ("scripts/use_teleop.sh", "scripts/run_teleop_dual.sh"):
                shutil.copy2(ROOT / name, package / name)
            (package / "scripts/dual_can.py").write_text(
                'import sys\nassert sys.argv[1:] == ["follower", "--require-up"]\n')
            (package / "scripts/env/pure_teleop_env.sh").write_text(
                'export NERO_RIGHT_LEADER_CAN=test_l NERO_RIGHT_FOLLOWER_CAN=test_f\n'
                'ros2() { printf "%s\\n" "$@"; }\n')

            def launch(*args):
                return subprocess.run([work / "teleop", *args], text=True, capture_output=True,
                                      env={"HOME": tmp, "PATH": "/usr/bin:/bin"})

            profiles = {
                "follower-soft": ([6.8]*4+[5.1, 4.25, 2.55], [.8, .8, .8, .7, .5, .4, .3]),
                "follower-35": ([2.8]*4+[2.1, 1.75, 1.05], [.473, .473, .473, .414, .296, .237, .177]),
                "follower-half": ([4.0]*4+[3.0, 2.5, 1.5], [.566, .566, .566, .495, .354, .283, .212]),
            }
            for mode, (kp, kd) in profiles.items():
                with self.subTest(mode=mode):
                    self.assertEqual(launch(mode, "--require-up").returncode, 2)
                    self.assertEqual(launch("right", mode).returncode, 2)
                    result = launch("right", mode, "--require-up")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for arg in ("role:=follower", "follower_control_mode:=mit_gravity",
                                "follower_mit_enable_gravity:=true",
                                f"follower_mit_kp:={kp}", f"follower_mit_kd:={kd}"):
                        self.assertIn(arg, result.stdout.splitlines())
                    with (base / ".cache/agilx-teleop/follower.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self.assertIn("从臂驱动已被占用", launch("right", mode, "--require-up").stderr)
            (package / "teleop").write_text("corrupt")
            for mode in profiles:
                self.assertIn("校验失败", launch("right", mode, "--require-up").stderr)

    def test_live_logs_detach_deploy_reattach_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("dual_arm_teleop", "scripts"):
                (base / name).mkdir()
            shutil.copy2(ROOT.parent / "tui", base / "tui")
            install_driver(base, '#!/bin/sh\necho $$ >> followers\necho starting-up\nsleep .3\necho feedback-ready >&2\nexec sleep 30\n')
            leader = base / "dual_arm_teleop/teleop"
            leader.write_text('#!/bin/sh\necho leader-ready\nexec sleep 30\n')
            package = base / "outputs/topcam_fp_center_20x30_02_100hz"
            deploy = package / "scripts/student_right"
            deploy.parent.mkdir(parents=True)
            (package / "topcam.sha256").touch()
            deploy.write_text('#!/bin/sh\nkill -0 "$BRIAN_TUI_FOLLOWER_PID" && echo "$BRIAN_TUI_FOLLOWER_PID $*" >> sessions\n')
            for tool in (leader, deploy):
                tool.chmod(0o755)
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=tmp)) as menu:
                def choose(key):
                    menu.expect_exact("选择 >")
                    menu.sendline(key)
                choose("2")
                choose("3")
                menu.expect_exact("starting-up")
                menu.expect_exact("feedback-ready")
                menu.send("b")
                menu.expect_exact("已返回遥操作菜单，右从臂继续运行。")
                choose("1")
                menu.expect_exact("leader-ready")
                menu.sendcontrol("c")
                choose("b")
                choose("7")
                for key in ("1", "3", "b"):
                    menu.expect_exact("TopCam >")
                    menu.sendline(key)
                choose("2")
                choose("3")
                menu.expect_exact("feedback-ready")
                menu.sendcontrol("c")
                menu.expect_exact("right follower 已停止")
                choose("q")
                menu.expect(pexpect.EOF)
            work = base / "dual_arm_teleop"
            pid = (work / "followers").read_text().strip()
            self.assertEqual((work / "sessions").read_text().splitlines(),
                             [f"{pid} topcam check centered", f"{pid} topcam deploy centered"])
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)

    def test_topcam_uses_rgb_solver_and_ctrl_c_returns_to_menu(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("dual_arm_teleop", "scripts", "camera_calibration"):
                (base / name).mkdir()
            for name in ("tui", "scripts/topcam_calibration"):
                shutil.copy2(ROOT.parent / name, base / name)
            uv = base / "uv"
            uv.write_text(
                '#!/bin/sh\n'
                'test -z "$PYTHONPATH$PYTHONHOME$VIRTUAL_ENV$LD_LIBRARY_PATH" || exit 4\n'
                'test "$UV_PROJECT_ENVIRONMENT" = "$PWD/envs/topcam" || exit 5\n'
                'if test -e args; then exit 7; fi\n'
                'echo "$$" > pid\nprintf "%s\\n" "$@" > args\n'
                'echo rgb-ready\nexec sleep 30\n'
            )
            uv.chmod(0o755)
            env = dict(os.environ, UV_BIN=str(uv), SSH_CONNECTION="test", PYTHONPATH="/ros",
                       PYTHONHOME="/ros", VIRTUAL_ENV="/other", LD_LIBRARY_PATH="/other")
            project = base / "camera_calibration"
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5, env=env) as menu:
                menu.expect_exact("6. TopCam 相机标定")
                menu.expect_exact("选择 >")
                self.assertFalse((project / "args").exists())
                menu.sendline("6")
                menu.expect_exact("rgb-ready")
                self.assertEqual((project / "args").read_text().splitlines(), [
                    "run", "--locked", "--no-dev", "--extra", "realsense",
                    "stereo-calibrate", "realsense", "--serial", "947522072236",
                    "--output", str(base / "data/calibration/top_rgb"), "--no-browser",
                ])
                menu.sendcontrol("c")
                menu.expect_exact("TopCam 标定已停止")
                menu.expect_exact("选择 >")
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((project / "pid").read_text()), 0)
                menu.sendline("6")
                menu.expect_exact("异常退出（7）")
                menu.expect_exact("选择 >")
                menu.sendline("q")
                menu.expect(pexpect.EOF)
            self.assertFalse((base / "data").exists())

    def test_activation_and_read_only_role_checks(self):
        env = dict(NERO_TELEOP_SCOPE="right", NERO_RIGHT_LEADER_CAN="can1",
                   NERO_RIGHT_FOLLOWER_CAN="can0", NERO_CAN_BITRATE="1000000")
        def link(name, bitrate):
            return CanLink(name, name == "can1", False, bitrate)
        with patch.dict(os.environ, env), patch.object(dual_can, "read_can_link", link), \
             patch.object(dual_can, "ensure_can_up") as enable:
            dual_can.prepare("activate")
            enable.assert_called_once_with({"right leader": "can1", "right follower": "can0"}, 1000000)
            enable.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "DOWN"):
                dual_can.prepare("follower", require_up=True)
            dual_can.prepare("leader", require_up=True)
            enable.assert_not_called()
