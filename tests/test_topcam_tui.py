"""Exercise the actual Bash menu in a temporary tree with no ROS or hardware."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.fixture
def menu(tmp_path):
    tui = tmp_path/"tui"
    shutil.copy2(Path(__file__).resolve().parents[1]/"tui", tui)
    candidate = tmp_path/"outputs/topcam_fp_student_20261214_100hz"
    driver = candidate/"dual_arm_teleop/teleop"
    executable(driver, """
echo "driver $$ $*" >> "$EVENTS"
exec sleep 8
""")
    (candidate/"topcam.sha256").write_text(
        f"{hashlib.sha256(driver.read_bytes()).hexdigest()}  dual_arm_teleop/teleop\n")
    launcher = """
if [[ -n "${BRIAN_TUI_FOLLOWER_PID:-}" ]]; then
  for i in {1..100}; do
    if grep -q '^driver ' "$EVENTS"; then break; fi
    sleep .01
  done
  kill -0 "$BRIAN_TUI_FOLLOWER_PID"
fi
echo "student ${BRIAN_TUI_FOLLOWER_PID:-none} $*" >> "$EVENTS"
if [[ "$2" == check ]]; then exit 1; fi
"""
    executable(candidate/"scripts/student_right", launcher)
    centered = tmp_path/"outputs/topcam_fp_center_20x30_02_100hz"
    executable(centered/"scripts/student_right", launcher.replace(
        'echo "student ', 'echo "centered '))
    (centered/"topcam.sha256").touch()
    executable(tmp_path/".foundationpose/preview", 'echo camera >> "$EVENTS"')
    executable(tmp_path/"scripts/topcam_calibration", 'echo calibration >> "$EVENTS"')
    executable(tmp_path/"dual_arm_teleop/teleop", 'echo "old driver $*" >> "$EVENTS"')
    executable(tmp_path/"scripts/student_right", 'echo "old $*" >> "$EVENTS"')
    executable(tmp_path/"scripts/student_observe", 'echo "old observe" >> "$EVENTS"')
    executable(tmp_path/"scripts/nero_next", 'echo "next $*" >> "$EVENTS"')
    events = tmp_path/"events"
    events.touch()
    env = dict(os.environ, EVENTS=str(events), XDG_STATE_HOME=str(tmp_path))
    env.pop("BRIAN_TUI_FOLLOWER_PID", None)

    def run(keys):
        result = subprocess.run([tui], input=keys, env=env, timeout=6, check=True,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return result.stdout, events.read_text().splitlines()
    return run


def test_recording_menu_and_renumbered_main_keys(menu, tmp_path):
    # Stop the gripper recorder before sourcing ROS or opening a CAN interface.
    tui = tmp_path/"tui"
    tui.write_text(tui.read_text().replace("record_right_gripper() (", 'record_right_gripper() (\n  echo gripper >> "$EVENTS"; exit 0'))
    text, calls = menu("0\n3\n4\n1\n2\nM\n2\nb\n4\n2\nb\n5\n6\nq\n")
    assert "5. NEXT 右从臂" in text and "6. TopCam 相机" in text and "7. TopCam 蒸馏" in text
    assert "夹爪原始数据" in text and "监听 MIT" in text
    assert "JS" not in text and "切换 NEXT 监听模式" not in text
    assert calls == ["camera", "gripper", "next record", "next record", "next record", "next ", "calibration"]


def test_main_keys_are_contiguous_and_no_hidden_ninth_entry(menu):
    text, calls = menu("9\nq\n")
    first = text.split("  q. 退出", 1)[0]
    assert [line.strip().split(". ", 1)[0] for line in first.splitlines()
            if line.startswith("  ")] == list("12345678")
    assert "请输入 1 至 8 或 q" in text and "仅 4 会驱动机械臂" not in text
    assert not calls


def test_main_menu_does_not_start_follower(menu):
    text, calls = menu("2\nq\n")
    assert "2. 遥操作" in text and "3. 启动右从臂并使能" in text
    assert "查看右从臂日志" not in text
    assert not calls


def test_teleop_has_no_recording_shortcut(menu):
    text, calls = menu("2\n1\n2\nb\nq\n")
    assert "NEXT 动作示范与录制" not in text
    assert calls == ["old driver right leader --require-up", "next feedback"]


def test_centered_is_default_for_all_modes(menu):
    text, calls = menu("7\n4\n1\n2\n3\nb\nq\n")
    assert "当前 20 × 30 cm" in text and "4. 离线自检" in text
    assert "TopCam 操作未完成" in text
    assert calls == [f"centered none topcam {mode} centered"
                     for mode in ("offline", "check", "preview", "deploy")]


def test_wide_and_original_are_explicit_and_reset_on_reentry(menu, tmp_path):
    wide = tmp_path/"outputs/topcam_fp_wide_20261214_100hz"
    executable(wide/"scripts/student_right", 'echo "wide $*" >> "$EVENTS"')
    (wide/"topcam.sha256").touch()
    text, calls = menu("7\nw\n4\n1\n2\n3\nC\n4\ns\n4\nb\n7\n4\nq\n")
    assert "当前 30 × 30 cm" in text and "当前 5 × 9 cm" in text
    assert calls == ["wide topcam offline wide", "wide topcam check wide",
                     "wide topcam preview wide", "wide topcam deploy wide",
                     "centered none topcam offline centered", "student none topcam offline student",
                     "centered none topcam offline centered"]


def test_missing_wide_deployment_never_starts_another_policy(menu):
    text, calls = menu("7\nw\n3\nb\nq\n")
    assert '未找到完整' in text and not calls


def test_missing_centered_never_falls_back(menu, tmp_path):
    (tmp_path/"outputs/topcam_fp_center_20x30_02_100hz/topcam.sha256").unlink()
    text, calls = menu("7\n3\nq\n")
    assert '未找到完整' in text and not calls


def test_topcam_log_return_reuses_driver_and_quit_reaps_it(menu):
    text, calls = menu("2\n3\nbb\n7\n1\nb\n2\n3\nbb\n7\n3\nb\nq\n")
    assert "查看右从臂日志（PID" in text
    pid = int(calls[0].split()[1])
    assert calls == [f"driver {pid} right follower --require-up",
                     f"centered {pid} topcam check centered", f"centered {pid} topcam deploy centered"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("key,other,mode,percent", [
    ("4", "5", "follower-soft", "85%"),
    ("5", "6", "follower-half", "50%"),
    ("6", "4", "follower-35", "35%"),
])
def test_soft_follower_reuses_log_and_refuses_live_switch_or_deploy(menu, tmp_path, key, other, mode, percent):
    executable(tmp_path/"dual_arm_teleop/teleop", 'echo "driver $$ $*" >> "$EVENTS"; exec sleep 8')
    # The mock offline check waits for the driver record before the TUI exits.
    text, calls = menu(f"2\n{key}\nb{other}\n3\nbb\n7\n4\n3\nb\nq\n")
    assert f"实时日志 · 柔顺试验档 KP {percent}" in text
    assert "不在线换档" in text and "抓取请先换回" in text
    pid = int(calls[0].split()[1])
    assert calls == [f"driver {pid} right {mode} --require-up",
                     f"centered {pid} topcam offline centered"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_corrupt_candidate_cannot_start_driver(menu, tmp_path):
    (tmp_path/"outputs/topcam_fp_student_20261214_100hz/dual_arm_teleop/teleop").write_text("exit 1")
    text, calls = menu("2\n3\nq\n")
    assert "未启动从臂" in text
    assert not calls


def test_missing_driver_never_runs_legacy_follower(menu, tmp_path):
    (tmp_path/"outputs/topcam_fp_student_20261214_100hz/dual_arm_teleop/teleop").unlink()
    text, calls = menu("2\n3\nq\n")
    assert "未启动从臂" in text and not calls
