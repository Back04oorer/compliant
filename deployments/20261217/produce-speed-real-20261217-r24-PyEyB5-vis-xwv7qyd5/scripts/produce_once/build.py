"""Assemble the standalone experiment next to the pinned Legion bundles."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
J = Path.home()/'Brian/compliant/outputs/topcam_fp_timing_10_warm_100hz'
FP = Path.home()/'Brian/produce-fp-20261216'
SIM = Path('sim/piper_fast_grasp')
J_PIN = '2ad6b2a415ac6c1b9c9679a49bfb1b7e1fd444a1060d422fe3ad955e906bd19a'
FP_PIN = '71fd816692c16104b7a4541704d8cee3d84ded3b53a0f99b8b06f7dd949a4565'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(package, manifest, pin):
    if digest(package/manifest) != pin:
        raise ValueError(manifest)
    subprocess.run(['sha256sum', '--quiet', '-c', manifest], cwd=package, check=True)
    return [Path(line[66:]) for line in (package/manifest).read_text().splitlines()]


def assemble():
    files = []
    for base, manifest, pin in [(FP, 'config/candidates/legion-produce-fp-20261216.sha256', FP_PIN),
                                (J, 'topcam.sha256', J_PIN)]:
        for path in verified(base, manifest, pin):
            if not (path.is_relative_to(SIM) or path.is_relative_to('sim/assets') or
                    path == Path('outputs/produce_dr_01/long.npz')):
                continue
            if (ROOT/path).exists():
                continue
            (ROOT/path).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(base/path, ROOT/path)
            files.append(path)
    meshes = Path('sim/assets/agx_arm_description/agx_arm_urdf')
    (ROOT/meshes).symlink_to(J/meshes, target_is_directory=True)
    # Reuse the J mux ownership, M, RUN, receipt and hold implementations.
    for name in ('student_deploy.py', 'student_right_bridge.py', 'student_policy_bridge.py'):
        path = Path('scripts')/name
        code = (J/path).read_text()
        if name == 'student_deploy.py':
            code = code.replace('抓取直接使用 IK 关节目标，无起步渐变或关节步长限幅', '单件抓抛使用七轴与夹爪 PPO')
            code = code.replace('进入 Student', '打开单次上抛窗口，G 触发一次')
        if name == 'student_policy_bridge.py':
            code = code.replace('("student_topcam" if topcam else "student_js")', '"produce_once"')
            start = code.index('            record("topcam"')
            end = code.index('        receipts =', start)
            code = code[:start]+f'''            record("topcam", variant="produce_once", policy="produce_incline_03",
                   workspace="produce_30x40", scene="d435-right-20261214", control_hz=100,
                   pick_sha256="{digest(ROOT/'outputs/produce_dr_01/long.npz')}",
                   swing_sha256="{digest(ROOT/'outputs/produce_incline_03/selected.npz')}")
'''+code[end:]
        (ROOT/path).write_text(code)
        files.append(path)
    shutil.copy2(ROOT/'scripts/produce_once/student_right', ROOT/'scripts/student_right')
    files.append(Path('scripts/student_right'))
    inputs = (ROOT/'inputs.sha256').read_text()
    (ROOT/'once.sha256').write_text(inputs+''.join(f'{digest(ROOT/p)}  {p}\n' for p in sorted(files)))
    print('Once pin', digest(ROOT/'once.sha256'))


if __name__ == '__main__':
    assemble()
