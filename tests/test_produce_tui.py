"""Exercise the Legion menu using only a temporary fake launcher."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def run_menu(tmp_path, keys, damaged=False):
    repo = tmp_path / 'compliant'
    (repo / 'dual_arm_teleop').mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parents[1] / 'tui', repo / 'tui')
    menu = tmp_path / 'tui'
    menu.symlink_to('compliant/tui')
    package = tmp_path / 'produce-fp-20261216'
    script = package / 'scripts/produce_fp'
    script.parent.mkdir(parents=True)
    script.write_text('#!/bin/bash\necho "LAUNCH $*"\nif [[ "$1" == --camera ]]; then exit 11; fi\n')
    script.chmod(0o755)
    manifest = package / 'config/candidates/legion-produce-fp-20261216.sha256'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f'{hashlib.sha256(script.read_bytes()).hexdigest()}  scripts/produce_fp\n')
    preview = tmp_path / "produce-fp-20261217-depth-vis-d87596zu"
    shutil.copytree(package, preview)
    staged = preview / "scripts/produce_fp"
    staged.write_text(staged.read_text().replace('echo "LAUNCH', 'echo "DEPTH"\necho "LAUNCH'))
    (preview / manifest.relative_to(package)).write_text(f"{hashlib.sha256(staged.read_bytes()).hexdigest()}  scripts/produce_fp\n")
    if damaged:
        script.write_text(script.read_text() + '# changed\n')
    return subprocess.run([menu], input=keys, cwd=tmp_path, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, check=True, timeout=4).stdout


def test_menu_modes_and_return(tmp_path):
    output = run_menu(tmp_path, '8\n1\n2\n3\nb\n8\nb\nq\n')
    assert '8. 三水果连续抓扔' in output
    assert [s for s in output.splitlines() if s.startswith('LAUNCH')] == [
        'LAUNCH --view --count 0', 'LAUNCH --camera', 'LAUNCH --count 6']
    assert '三水果任务未完成（11）' in output
    assert output.count('8. 三水果连续抓扔') == 3
    assert output.count('DEPTH') == 1 and 'DEPTH\nLAUNCH --camera' in output


def test_bad_package_cannot_run(tmp_path):
    output = run_menu(tmp_path, '8\n1\nb\nq\n', damaged=True)
    assert '校验失败' in output
    assert 'LAUNCH' not in output


def test_entering_menu_does_not_launch(tmp_path):
    output = run_menu(tmp_path, '8\n0\nb\nq\n')
    assert '六件离线自检' in output and 'LAUNCH' not in output


def fake_r24(tmp_path, monkeypatch, busy=False):
    script = tmp_path / "produce-speed-real-20261217-r24-PyEyB5-vis-xwv7qyd5/scripts/student_right"
    script.parent.mkdir(parents=True)
    script.write_text('#!/bin/bash\ntest "$BRIAN_SPEED_PIN" = "bceeffeb5bfbdde75ddf4899f7cae803310a31441982338dfbe275923477752a" || exit 1\necho "SPEED $*"\n')
    script.chmod(0o755)
    system = tmp_path / "systemctl"
    system.write_text("#!/bin/bash\nexit " + ("0" if busy else "3") + "\n")
    system.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path)+":"+os.environ["PATH"])


def test_only_r24_is_live(tmp_path, monkeypatch):
    fake_r24(tmp_path, monkeypatch)
    out = run_menu(tmp_path, "8\n4\nb\nq\n")
    assert "PPO 高位回收" in out and "香蕉 FP 2D TABLE 可抓" in out
    assert "减少关节折返 · 异步视觉" in out
    assert "4. 真机连续低弧线 r24 · 200 Hz · PPO 高位回收 · +Y 中段扩区 · 反馈延迟补偿" in out and "12×5 cm" in out and "−36 cm" in out and "仅 4 会驱动机械臂" in out
    assert "PPO 下探 · 闭爪反馈" in out and "RUN 自动抓抛" in out and "空区等待来料" in out
    assert "3 帧稳定" in out and "即使空区也禁止伸手" in out
    assert "G 启动循环" not in out and "按 G" not in out
    assert "遮挡追踪" in out and "PARTIAL 和 OCCLUDED" in out
    assert "回收会经过工作区上方" in out
    assert "闭爪试提" in out and "同 ID" in out and "READY" in out
    assert "真机连续低弧线 r24" in out
    assert "P 本件后暂停" in out and "PPO 自主重抓" in out
    assert "PPO 自选腕姿" in out and "55 cm" in out
    assert "30×30 cm" in out and "自动重试一次" not in out
    assert "−Y" in out and "飞过原接料盘" in out and "腕部上抛" not in out
    assert [s for s in out.splitlines() if s.startswith("SPEED")] == ["SPEED deploy"]
    assert "LAUNCH " not in out


def test_removed_choices(tmp_path, monkeypatch):
    fake_r24(tmp_path, monkeypatch)
    out = run_menu(tmp_path, "8\n5\n6\n7\n8\nb\nq\n")
    assert out.count("请输入 1 至 4 或 b。") == 4
    assert "SPEED " not in out and "LAUNCH " not in out


def test_speed_busy_preview(tmp_path, monkeypatch):
    fake_r24(tmp_path, monkeypatch, busy=True)
    out = run_menu(tmp_path, "8\n4\nb\nq\n")
    assert "按 Q 释放相机" in out and "SPEED " not in out

def test_can_failure_is_explicit(tmp_path, monkeypatch):
    fake_r24(tmp_path, monkeypatch)
    script = tmp_path / "produce-speed-real-20261217-r24-PyEyB5-vis-xwv7qyd5/scripts/student_right"
    script.write_text("#!/bin/bash\necho '右从臂 can0 连续 3 次未收到完整 CAN 反馈，未进入 M 回位。' >&2\nexit 1\n")
    out = run_menu(tmp_path, "8\n4\nb\nq\n")
    assert "未进入 M 回位" in out and "连续低弧线未完成" not in out
