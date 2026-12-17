"""Build the opt-in J bundle from the audited no-wait package and a Legion TUI snapshot."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil
from subprocess import run

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCHIVE = REPO/'outputs/legion_live_08_20261215/v3'
SOURCE = ARCHIVE/'outputs/topcam_fp_compliant_08_100hz'
TARGET = Path('outputs/topcam_fp_timing_10_vision_100hz')
EXTERNAL = ('dual_arm_teleop/', '.foundationpose/', 'data/', 'config/', 'sim/assets/')
MODEL = Path('outputs/pose_student/timing_10/curve5/ppo_000.pt')
STUDENT = '140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962'
SOURCE_PIN = 'f894f8b5244c4c86be5632cd7638bf2a886b15d36b1ce9225f4f41b9f4df8a50'
VERIFY_PIN = '67eb8a1e14c83d9a2207ab996d57296db54edbd7791c8ecf9838b6a8f667d0f9'
P_PIN = '4074031925a560604ab40a5026dcf7f5279bcf1778fcce18e71b5657db6943d0'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(path, expected):
    if digest(path)!=expected:
        raise ValueError(f'Unexpected input {path}')


def copy(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(src, dst)


def patch(folder, name):
    run(['patch','--batch','--forward','--fuzz=0','--no-backup-if-mismatch','-p1','-i',HERE/name],
        cwd=folder,check=True)


def build(menu, out):
    require(SOURCE/'topcam.sha256', SOURCE_PIN)
    require(ARCHIVE/'verify.py', VERIFY_PIN)
    require(REPO/MODEL, STUDENT)
    if f'local legion_pin={P_PIN}' not in menu.read_text() or 'timing_pin=' in menu.read_text():
        raise ValueError('Expected Legion menu with the original P entry')
    out.mkdir(parents=True,exist_ok=False)
    bundle = out/TARGET
    records = {}
    for line in (SOURCE/'topcam.sha256').read_text().splitlines():
        checksum, name = line.split()
        if name.startswith(EXTERNAL):
            records[name] = checksum
            continue
        require(SOURCE/name, checksum)
        copy(SOURCE/name, bundle/name)
    copy(REPO/MODEL, bundle/MODEL)
    patch(bundle,'recipe.patch')
    patch(bundle,'home_entry.patch')
    patch(bundle,'vision.patch')
    copy(HERE/'cube_visibility.py',bundle/'sim/piper_fast_grasp/cube_visibility.py')
    require(bundle/MODEL,STUDENT)
    for path in bundle.rglob('*'):
        if path.is_file():
            records[str(path.relative_to(bundle))] = digest(path)
    manifest = bundle/'topcam.sha256'
    manifest.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(records.items())))
    copy(manifest,out/'config/candidates/legion-topcam-timing-10.sha256')
    copy(menu,out/'tui')
    copy(ARCHIVE/'verify.py',out/'verify.py')
    patch(out,'entry.patch')
    text = (out/'tui').read_text()
    if text.count('TIMING_SHA256')!=1:
        raise ValueError('Missing J pin')
    (out/'tui').write_text(text.replace('TIMING_SHA256',digest(manifest)))
    copy(HERE/'menu_checks.py',out/'tests/test_topcam_timing_tui.py')
    copy(HERE/'home_checks.py',out/'tests/test_topcam_timing_home.py')
    copy(HERE/'vision_checks.py',out/'tests/check_topcam_timing_vision.py')
    for path in (out/'tui',bundle/'scripts/student_right'):
        run(['bash','-n',path],check=True)
    print('TUI before',digest(menu),'after',digest(out/'tui'))
    print('Manifest',digest(manifest),len(records),'files')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('menu',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    build(args.menu,args.out)
