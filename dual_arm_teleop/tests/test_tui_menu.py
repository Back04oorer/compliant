import os
from pathlib import Path
import shutil
import pexpect
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dual_can
from pure_teleop.internal.can_setup import CanLink


class TuiMenuTest(unittest.TestCase):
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
                for key in ("2", "4"):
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
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=tmp)) as menu:
                for choice in ("1", "2", "2", "1"):
                    menu.expect_exact("选择 >")
                    menu.sendline(choice)
                menu.expect_exact("driver right follower --require-up")
                menu.expect_exact("right follower 已退出")
                menu.expect_exact("选择 >")
                menu.sendline("q")
                menu.expect(pexpect.EOF)
            self.assertEqual((work / "calls").read_text().splitlines(),
                             ["right activate", "right leader --require-up", "right follower --require-up"])

    def test_live_logs_detach_deploy_reattach_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("dual_arm_teleop", "scripts"):
                (base / name).mkdir()
            shutil.copy2(ROOT.parent / "tui", base / "tui")
            follower = base / "dual_arm_teleop/teleop"
            follower.write_text('#!/bin/sh\necho $$ >> followers\necho starting-up\nsleep .3\necho feedback-ready >&2\nexec sleep 30\n')
            deploy = base / "scripts/student_right"
            deploy.write_text('#!/bin/sh\nkill -0 "$BRIAN_TUI_FOLLOWER_PID" && echo "$BRIAN_TUI_FOLLOWER_PID" >> sessions\n')
            for tool in (follower, deploy):
                tool.chmod(0o755)
            with pexpect.spawn(str(base / "tui"), encoding="utf-8", timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=tmp)) as menu:
                def choose(key):
                    menu.expect_exact("选择 >")
                    menu.sendline(key)
                choose("2")
                choose("1")
                menu.expect_exact("starting-up")
                menu.expect_exact("feedback-ready")
                menu.send("b")
                choose("5")
                choose("5")
                choose("2")
                choose("1")
                menu.expect_exact("feedback-ready")
                menu.sendcontrol("c")
                menu.expect_exact("right follower 已停止")
                choose("q")
                menu.expect(pexpect.EOF)
            pid = (follower.parent / "followers").read_text().strip()
            self.assertEqual((follower.parent / "sessions").read_text().splitlines(), [pid, pid])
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
                menu.expect_exact("8. TopCam 相机标定")
                menu.expect_exact("选择 >")
                self.assertFalse((project / "args").exists())
                menu.sendline("8")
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
                menu.sendline("8")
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
