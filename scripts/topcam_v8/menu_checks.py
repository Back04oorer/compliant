"""Install under tests/test_topcam_legion_tui.py. All executables are inert test doubles."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest


@pytest.fixture
def menu(tmp_path):
    def script(rel, command):
        p = tmp_path/rel
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text("#!/bin/bash\nset -eu\n"+command+"\n")
        p.chmod(0o755)
        return p

    def pin(root, rel, command):
        exe = script(root/rel, command)
        manifest = tmp_path/root/"topcam.sha256"
        manifest.write_text(hashlib.sha256(exe.read_bytes()).hexdigest()+"  "+rel+"\n")
        return hashlib.sha256(manifest.read_bytes()).hexdigest()

    outputs = Path("outputs")
    current = outputs/"topcam_fp_compliant_08_100hz"
    entry = "scripts/student_right"
    pin(outputs/"topcam_fp_student_20261214_100hz", "dual_arm_teleop/teleop", "exec sleep 8")
    pin(outputs/"topcam_fp_center_20x30_02_100hz", entry, 'echo "C $*" >> "$EVENTS"')
    script("dual_arm_teleop/teleop", "exec sleep 8")
    digest = pin(current, entry, 'test -n "$BRIAN_LEGION_PIN"\necho "P $*" >> "$EVENTS"')
    source = (Path(__file__).resolve().parents[1]/"tui").read_text()
    text, count = re.subn("local legion_pin=[a-f0-9]{64}", "local legion_pin="+digest, source)
    assert count == 1
    ui = tmp_path/"tui"
    ui.write_text(text)
    ui.chmod(0o755)
    events = tmp_path/"events"
    events.touch()

    def check(keys):
        proc = subprocess.run([ui], check=True, input=keys+"\nq\n", text=True, timeout=6,
                              env=dict(os.environ, EVENTS=str(events), XDG_STATE_HOME=str(tmp_path)),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return proc.stdout, events.read_text().splitlines()
    return tmp_path/current, check


def test_explicit_p_and_reentry(menu):
    _, run = menu
    out, calls = run("8\np\n4\n1\n2\n3\nK\nc\n4\np\nb\n8\n4")
    assert "当前 P" in out
    assert calls == ["P topcam "+mode+" legion" for mode in ("offline", "check", "preview", "deploy", "results")] + [
        "C topcam offline centered", "C topcam offline centered"]


@pytest.mark.parametrize("choice", ["3", "4", "5", "6", "7"])
def test_follower_profiles(menu, choice):
    _, run = menu
    out, calls = run("3\n"+choice+"\nbb\n8\np\n3")
    if choice == "3":
        assert calls == ["P topcam deploy legion"]
    else:
        assert not calls and "请先换回" in out


@pytest.mark.parametrize("fault", ["file", "manifest", "missing"])
def test_no_fallback(menu, fault):
    root, run = menu
    if fault == "file":
        (root/"scripts/student_right").write_text("#!/bin/bash\nexit 1\n")
    elif fault == "manifest":
        (root/"topcam.sha256").write_text("")
    else:
        (root/"topcam.sha256").unlink()
    out, calls = run("8\nP\n4\n3")
    assert not calls
    assert "校验未通过" in out or "未找到完整" in out
