"""Exercise the real menu in a temporary tree with only fake drivers."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import pexpect


class ReturnMenuTest(unittest.TestCase):
    def test_monitor_follows_v21(self):
        self.check_menu('7','V2.1')

    def test_monitor_follows_v30(self):
        self.check_menu('9','V3.0')

    def test_monitor_and_calibration_v31(self):
        self.check_menu('10','V3.1')

    def check_menu(self,key,version):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy2(Path(__file__).resolve().parents[1]/'tui', root/'tui')
            def executable(name, body):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('#!/bin/bash\n'+body)
                path.chmod(0o755)
                return path

            pkg = Path('outputs/topcam_fp_student_20261214_100hz')
            driver = executable(pkg/'dual_arm_teleop/teleop', 'exit 1')
            (root/pkg/'topcam.sha256').write_text(
                hashlib.sha256(driver.read_bytes()).hexdigest()+'  dual_arm_teleop/teleop\n')
            executable('dual_arm_teleop/teleop', """
echo "test $2"
if [[ $2 == follower-v21 || $2 == follower-v30 || $2 == follower-v31 ]]; then
  version=V2.1
  if [[ $2 == follower-v30 ]]; then version=V3.0; fi
  if [[ $2 == follower-v31 ]]; then
    version=V3.1
    read -rn1 key < "$BRIAN_CAL_FIFO"
    echo "$key" > cal_key
  fi
  while [[ ! -s leader ]]; do sleep .05; done
  for n in 1 2; do
    echo "[python3-2] $version · 主臂指令正常 · 从臂超出 SDK 限位（J4实测） · 自适应回位暂停 · KP 35.0% · $n"
  done
  echo "[python3-2] $version · 主臂指令正常 · 柔顺就绪 · KP 35.0%"
fi
if [[ $2 == follower-* ]]; then exec sleep 15; fi
echo "$2" > leader
sleep .8
""")
            executable('scripts/nero_next', """
echo "$*" >> calls
if [[ $2 != --watch ]]; then echo 'summary test'; exit; fi
echo 'watch test'
while kill -0 "$3" 2>/dev/null; do
  if [[ -s leader ]]; then
    mode=$(cat leader)
    if [[ "$mode" != "$last" ]]; then echo "live sample $mode"; last=$mode; fi
  fi
  sleep .05
done
echo 'stopped'
""")
            with pexpect.spawn(str(root/'tui'), encoding='utf-8', timeout=5,
                               env=dict(os.environ, XDG_STATE_HOME=folder)) as menu:
                def choose(key):
                    menu.expect_exact('选择 >')
                    menu.sendline(key)
                choose('2')
                choose(key)
                menu.expect_exact('watch test')
                menu.send('b')
                choose('0')
                menu.expect_exact('test leader-no-feedback')
                if version=='V3.1':
                    menu.sendline('c')
                menu.expect_exact('主臂指令正常 · 从臂超出 SDK 限位（J4实测） · 自适应回位暂停')
                before = menu.before
                menu.expect_exact('主臂指令正常 · 柔顺就绪')
                self.assertNotIn('J4实测', menu.before)
                if 'live sample leader-no-feedback' not in before + menu.before:
                    menu.expect_exact('live sample leader-no-feedback')
                choose('1')
                menu.expect_exact('test leader\r\n')
                menu.expect_exact('live sample leader\r\n')
                choose('8')
                menu.expect_exact('summary test')
                choose('3')
                menu.expect_exact('watch test')
                menu.sendcontrol('c')
                menu.expect_exact('right follower 已停止')
                choose('6')
                menu.expect_exact('test follower-35')
                menu.send('b')
                choose('q')
                menu.expect(pexpect.EOF)
            calls = (root/'dual_arm_teleop/calls').read_text().splitlines()
            if version=='V3.1':
                self.assertEqual((root/'dual_arm_teleop/cal_key').read_text().strip(),'c')
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[0].startswith('return_accuracy --watch '))
            self.assertEqual(calls[1], 'return_accuracy')
            log, = (root/'runs').rglob('events.log')
            self.assertIn('stopped', log.read_text())
            self.assertIn(version, (log.parent/'controller.txt').read_text())
