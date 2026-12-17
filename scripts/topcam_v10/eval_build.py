"""Build the opt-in V7-J evaluation package without modifying the original J or P."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run

import build as j

PIN = '3cee8ba21b9af9ac29c649f50d7e9e243d0324227c52fe2cb9ff4bba56e26b38'
TARGET = Path('outputs/topcam_fp_timing_10_eval_100hz')
MANIFEST = Path('config/candidates/legion-topcam-timing-10-eval.sha256')


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'Unexpected {path} for {old}')
    path.write_text(text.replace(old, new))


def build(menu, out, *, occlusion=False, warm=False):
    j.build(menu, out)
    occlusion = occlusion or warm
    target = Path('outputs/topcam_fp_timing_10_occlusion_100hz') if occlusion else TARGET
    candidate = Path('config/candidates/legion-topcam-timing-10-occlusion.sha256') if occlusion else MANIFEST
    if warm:
        target = Path('outputs/topcam_fp_timing_10_warm_100hz')
        candidate = Path('config/candidates/legion-topcam-timing-10-warm.sha256')
    bundle = (out/j.TARGET).rename(out/target)
    manifest = bundle/'topcam.sha256'
    j.require(manifest, PIN)
    j.patch(bundle, 'eval.patch')
    j.patch(out, 'eval_checks.patch')
    if occlusion:
        j.patch(bundle, 'occlusion.patch')
        j.patch(out, 'occlusion_checks.patch')
    if warm:
        j.patch(bundle, 'warm.patch')
        j.patch(out, 'warm_checks.patch')
        run(['bash', '-n', bundle/'scripts/student_right'], check=True)
    records = []
    for line in manifest.read_text().splitlines():
        checksum, name = line.split()
        if not name.startswith(j.EXTERNAL):
            checksum = j.digest(bundle/name)
        records.append(f'{checksum}  {name}\n')
    manifest.write_text(''.join(records))
    j.copy(manifest, out/candidate)
    (out/'config/candidates/legion-topcam-timing-10.sha256').unlink()
    for file in ['tui', 'tests/test_topcam_timing_home.py', 'tests/test_topcam_timing_tui.py']:
        replace(out/file, j.TARGET.name, target.name)
    replace(out/'tui', PIN, j.digest(manifest))
    replace(out/'tui', '140e5b68 · 遮挡保持', '140e5b68 · 策略观察 · 遮挡保持')
    if occlusion:
        replace(out/'tui', '策略观察 · 遮挡保持', '策略观察 · 持续遮挡保持 · 指令间隔 300 ms')
    if warm:
        replace(out/'tui', '策略观察 · 持续遮挡保持', '策略观察 · FP 预加载 · 持续遮挡保持')
    replace(out/'tui', "echo '  让位限时 0.75 s、指尖偏移限 65 mm。", "echo '  让位时长、偏移和疑似空夹只记录。")
    run(['bash', '-n', out/'tui'], check=True)
    print('Eval', j.digest(manifest), len(records), 'files')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('menu', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--occlusion', action='store_true', help='Continue J during confirmed gripper occlusion')
    parser.add_argument('--warm', action='store_true', help='Preload FoundationPose during J homing with occlusion support')
    args = parser.parse_args()
    build(args.menu, args.out, occlusion=args.occlusion, warm=args.warm)
