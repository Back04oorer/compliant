import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dual_can
from pure_teleop.internal.can_setup import CanLink


class TuiMenuTest(unittest.TestCase):
    def test_menu_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            shutil.copy2(ROOT.parent / "tui", base / "tui")
            work = base / "dual_arm_teleop"
            work.mkdir()
            stub = work / "teleop"
            stub.write_text('#!/bin/sh\necho "$*" >> calls\n')
            stub.chmod(0o755)
            preview = base / ".foundationpose" / "preview"
            preview.parent.mkdir()
            preview.write_text('#!/bin/sh\necho preview >> calls\n')
            preview.chmod(0o755)
            subprocess.run([base / "tui"], input="1\n2\n1\n2\nb\n3\nq\n",
                           text=True, capture_output=True, check=True, timeout=5)
            self.assertEqual((work / "calls").read_text().splitlines(),
                             ["right activate", "right follower --require-up", "right leader --require-up", "preview"])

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
