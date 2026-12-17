"""Test menu routing in an isolated directory with only inert command stubs."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest


@pytest.fixture
def ui(tmp_path):
    def executable(name, body):
        name.parent.mkdir(parents=True, exist_ok=True)
        name.write_text('#!/bin/bash\nset -e\n'+body+'\n')
        name.chmod(0o755)

    (tmp_path/'dual_arm_teleop').mkdir()
    source = (Path(__file__).resolve().parents[1]/'tui').read_text()
    candidate = tmp_path/'outputs/topcam_v7_duration_07'
    executable(candidate/'launch', 'echo "v7 $*" >> "$EVENTS"')
    manifest = candidate/'v7.sha256'
    digest = hashlib.sha256((candidate/'launch').read_bytes()).hexdigest()
    manifest.write_text(f'{digest}  launch\n')
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    source, n = re.subn('local manifest=[a-f0-9]{64}', 'local manifest='+pin, source)
    assert n == 1
    menu = tmp_path/'tui'
    menu.write_text(source)
    menu.chmod(0o755)
    centered = tmp_path/'outputs/topcam_fp_center_20x30_02_100hz'
    executable(centered/'scripts/student_right', 'echo "centered $*" >> "$EVENTS"')
    (centered/'topcam.sha256').touch()
    events = tmp_path/'events'
    events.touch()

    def run(keys):
        call = subprocess.run([menu], input='7\nv\n'+keys+'\nq\n', text=True, check=True,
                              timeout=6, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=dict(os.environ, EVENTS=str(events)))
        return call.stdout, events.read_text().splitlines()
    return candidate, run


def test_v7_has_no_route_to_hardware(ui):
    _, run = ui
    out, events = run('3\n1\n2\n4\nd\nR\nF\nt\na\n3')
    assert out.count('未向机械臂发指令') == 2
    assert events == ['v7 '+key for key in ('check','preview','offline','demo','logs','forces','duration','onsets')]


def test_v7_explicit_centered_and_reentry(ui):
    _, run = ui
    _, events = run('C\n4\nV\nb\n7\n4')
    assert events == ['centered topcam offline centered']*2


@pytest.mark.parametrize('fault', ('missing','changed','repinned'))
def test_bad_v7_never_starts_another_policy(ui, fault):
    folder, run = ui
    launcher = folder/'launch'
    if fault == 'missing':
        launcher.rename(folder/'unavailable')
    else:
        launcher.write_text(launcher.read_text()+'# modified\n')
        if fault == 'repinned':
            (folder/'v7.sha256').write_text(hashlib.sha256(launcher.read_bytes()).hexdigest()+'  launch\n')
    out, events = run('4\n3\n2')
    assert '校验未通过' in out and not events
