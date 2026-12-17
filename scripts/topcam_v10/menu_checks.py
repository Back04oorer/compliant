"""Exercise J selection in a temporary TUI tree with inert launcher and driver doubles."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest


@pytest.fixture
def menu(tmp_path):
    def program(path,body):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
        path.chmod(0o755)

    def fake(folder,key,name):
        root = tmp_path/'outputs'/folder
        exe = root/'scripts/student_right'
        check = 'test -n "$BRIAN_'+key.upper()+'_PIN"\n' if key else ''
        program(exe,check+'echo "'+name+' $*" >> "$EVENTS"')
        index = root/'topcam.sha256'
        index.write_text(hashlib.sha256(exe.read_bytes()).hexdigest()+'  scripts/student_right\n')
        return root,hashlib.sha256(index.read_bytes()).hexdigest()

    entries = [('topcam_fp_timing_10_vision_100hz','timing','J'),
               ('topcam_fp_compliant_08_100hz','legion','P'),
               ('topcam_fp_center_20x30_02_100hz','','C')]
    source = (Path(__file__).resolve().parents[1]/'tui').read_text()
    for folder,key,name in entries:
        root,digest = fake(folder,key,name)
        if key:
            marker = 'local '+key+'_pin='
            source,count = re.subn(marker+'[a-f0-9]{64}',marker+digest,source)
            assert count==1
    program(tmp_path/'dual_arm_teleop/teleop','exec sleep 8')
    driver = tmp_path/'outputs/topcam_fp_student_20261214_100hz/dual_arm_teleop/teleop'
    program(driver,'exec sleep 8')
    (driver.parents[1]/'topcam.sha256').write_text(
        hashlib.sha256(driver.read_bytes()).hexdigest()+'  dual_arm_teleop/teleop\n')
    program(tmp_path/'scripts/nero_next','exit 0')
    ui = tmp_path/'tui'
    ui.write_text(source)
    ui.chmod(0o755)
    log = tmp_path/'log'
    log.touch()

    def run(keys):
        env = dict(os.environ,EVENTS=str(log),XDG_STATE_HOME=str(tmp_path))
        for var in ('BRIAN_TUI_FOLLOWER_PID','BRIAN_TIMING_PIN','BRIAN_LEGION_PIN'):
            env.pop(var,None)
        result = subprocess.run([ui],input=keys+'\nq\n',text=True,timeout=6,check=True,env=env,
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        return result.stdout,log.read_text().splitlines()

    return tmp_path/'outputs'/entries[0][0],run


def test_modes_are_isolated(menu):
    _,run = menu
    text,calls = run('8\nJ\n4\n1\n2\n3\nk\np\nK\n4\nV\n3\nj\n4\nb\n8\n4')
    assert "当前 J" in text and "遮挡保持" in text and '140e5b68' in text and '当前 P' in text
    assert calls==['J topcam '+m+' timing' for m in ('offline','check','preview','deploy','results')]+[
        'P topcam results legion','P topcam offline legion','J topcam offline timing','C topcam offline centered']


@pytest.mark.parametrize('fault',['manifest','file','missing'])
def test_no_fallback(menu,fault):
    root,run = menu
    if fault=='missing':
        (root/'topcam.sha256').unlink()
    elif fault=='file':
        (root/'scripts/student_right').write_text('#!/bin/bash\nexit 1\n')
    else:
        (root/'topcam.sha256').write_text('')
    text,calls = run('8\nj\n4\n3\nk')
    assert not calls and ('J 时序版校验未通过' in text or '未找到完整' in text)


@pytest.mark.parametrize('choice',['3','4','5','6','7','9'])
def test_only_standard_follower(menu,choice):
    _,run = menu
    text,calls = run('3\n'+choice+'\nbb\n8\nJ\n3')
    if choice=='3':
        assert calls==['J topcam deploy timing']
    else:
        assert not calls and '请先换回' in text
