"""Build an isolated V7 runtime. The Legion installation reuses its verified centered assets."""
import argparse
import base64
import csv
import hashlib
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[2]
SIM = Path('sim/piper_fast_grasp')
STUDENTS = Path('outputs/pose_student')
RUN = STUDENTS / 'compliant_duration_07'
MODULES = """
__init__ compliant_eval compliant_policy compliant_vision deadline_env env foundation_pose
gpu_policy measured_control measured_ppo mit_fp_vision mit_ppo mit_student mit_tracking
mit_trial_eval model residual_eval residual_observer residual_policy residual_student run_record
student_guard student_right student_trial timed_eval topcam_deploy topcam_workspace train_mit_student
"""


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def copy_runtime(dst):
    # Keep the wheel's Python bindings, native libraries, plugins and notices
    # together. Never install into the host's shared FoundationPose environment.
    site = ROOT / '.foundationpose/env/lib/python3.11/site-packages'
    record = site / 'mujoco_core-4.1.0.dist-info/RECORD'
    for name, checksum, _ in csv.reader(record.read_text().splitlines()):
        if not checksum or not name.startswith(('mujoco/', 'mujoco_core-4.1.0.dist-info/')):
            continue
        if '..' in Path(name).parts:
            raise ValueError(name)
        source = site/name
        value = base64.urlsafe_b64encode(bytes.fromhex(digest(source))).decode().rstrip('=')
        if checksum != 'sha256='+value:
            raise ValueError('MuJoCo file differs from wheel record: '+name)
        (dst/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dst/name)


def build(dst):
    dst.mkdir(parents=True, exist_ok=False)
    copy_runtime(dst/'runtime')
    files = [SIM / (name+'.py') for name in MODULES.split()]
    files.extend([SIM/'d435_right_20261214.xml', SIM/'d435_right_cube.xml',
                  STUDENTS/'topcam_center_20x30_02/fit/student.pt',
                  STUDENTS/'compliant_range_06/train/soft_032.pt', RUN/'train/soft_012.pt',
                  RUN/'mujoco_demos/live.py', 'outputs/mit_sysid/next_20261214_121443/fit.json',
                  'outputs/mit_sysid/grasp_open_first_121443/legion/student_right_gripper.json'])
    for item in files:
        (dst/item).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT/item, dst/item)
    for name in ['session.py','launch','read_bags.py']:
        shutil.copyfile(Path(__file__).with_name(name), dst/name)
    (dst/'launch').chmod(0o755)
    (dst/'videos').mkdir()
    for name in ['NERO_duration.mp4','NERO_two_seconds.mp4','NERO_onset.mp4']:
        shutil.copyfile(ROOT/RUN/'mujoco_demos'/name, dst/'videos'/name)
    manifest = ''.join(f'{digest(f)}  {f.relative_to(dst)}\n' for f in sorted(dst.rglob('*')) if f.is_file())
    (dst/'v7.sha256').write_text(manifest)
    archive = dst.parent / (dst.name+'.tar.gz')
    with tarfile.open(archive, 'x:gz') as tar:
        tar.add(dst, arcname='.')
    print(digest(archive),archive)
    print(digest(dst/'v7.sha256'),dst/'v7.sha256')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
