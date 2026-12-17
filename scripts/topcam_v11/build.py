"""Create a separate continuous J candidate from the pinned J package."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.topcam_v10 import build as j

PIN = '3cee8ba21b9af9ac29c649f50d7e9e243d0324227c52fe2cb9ff4bba56e26b38'
MODULE = Path('sim/piper_fast_grasp')
TARGET = Path('outputs/topcam_fp_continuous_11_100hz')
ACTOR = Path('outputs/pose_student/continuous_11/actor.pt')
MANIFEST = Path('config/candidates/legion-topcam-continuous-11.sha256')


def replace(path, pairs):
    data = path.read_text()
    for source, updated in pairs:
        if data.count(source) != 1:
            raise ValueError(f'Unexpected {path} version for {source}')
        data = data.replace(source, updated)
    path.write_text(data)


def menu(path, pin):
    replace(path, [(str(j.TARGET), str(TARGET)), (PIN, pin),
                   ('J 切到夹爪时序版', 'J 切到连续 PPO 版'),
                   ('J. 夹爪时序版', 'J. 连续 PPO 版'),
                   ('夹爪时序版 140e5b68', '连续 PPO 版 140e5b68'),
                   ('居中 · V7 + Legion XYZ 估力', '居中 · Legion XYZ 估力'),
                   ('让位限时 0.75 s、指尖偏移限 65 mm。S 是保持，非急停。\'\n            echo \'  K. 查看 J 的抓取结果和让位步数',
                    '全程连续修正。S 是保持，非急停。\'\n            echo \'  K. 查看 J 的抓取结果和最大指令修正')])
    subprocess.run(['bash', '-n', path], check=True)


def build(out, actor):
    j.build(ROOT/'outputs/legion_timing_10_20261215/source/tui', out)
    bundle = out/TARGET
    (out/j.TARGET).rename(bundle)
    manifest = bundle/'topcam.sha256'
    j.require(manifest, PIN)
    for folder, name in ((bundle, 'controller.patch'), (out, 'checks.patch')):
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', HERE/name],
                       cwd=folder, check=True)
    j.copy(actor, bundle/ACTOR)
    j.copy(HERE/'legion_live.py', bundle/MODULE/'legion_live.py')
    j.copy(ROOT/MODULE/'continuous_policy.py', bundle/MODULE/'continuous_policy.py')
    replace(bundle/'scripts/student_policy_bridge.py', [('ACTOR_DIGEST', j.digest(actor))])
    external = {n:h for h,n in (line.split() for line in manifest.read_text().splitlines())
                if n.startswith(j.EXTERNAL)}
    for path in bundle.rglob('*'):
        if path.is_file() and path != manifest:
            external[str(path.relative_to(bundle))] = j.digest(path)
    manifest.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(external.items())))
    j.copy(manifest, out/MANIFEST)
    menu(out/'tui', j.digest(manifest))
    replace(out/'tests/test_topcam_timing_tui.py', [(j.TARGET.name, TARGET.name)])
    replace(out/'tests/test_topcam_timing_home.py', [(j.TARGET.name, TARGET.name)])
    print('Continuous J', j.digest(manifest), len(external), 'files')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('actor', type=Path)
    args = cli.parse_args()
    build(args.out, args.actor)
