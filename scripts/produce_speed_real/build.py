"""Assemble in a fresh release directory on Legion. No device access."""

import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R2 = Path.home() / "Brian/produce-once-20261216-r2"
PIN = "685edfe5760e4439994f98ea54a11fc3af2bb1bf69f4fdd7b43ed346895d651f"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root, name):
    subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=root, check=True)
    return [Path(row[66:]) for row in (root / name).read_text().splitlines()]


def update(path, edits):
    original = path.read_text()
    for old, new in edits:
        if old not in original:
            raise ValueError(f"{path}: expected {old!r}")
        original = original.replace(old, new)
    path.write_text(original)


def assemble():
    if digest(R2 / "once.sha256") != PIN:
        raise ValueError("R2 package mismatch")
    files = verify(ROOT, "inputs.sha256")
    for path in verify(R2, "once.sha256"):
        dest = ROOT / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            raise ValueError(f"Would overwrite {path}")
        shutil.copy2(R2 / path, dest)
        files.append(path)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to((R2 / mesh).resolve(strict=True), target_is_directory=True)
    scripts = ROOT / "scripts"
    update(
        scripts / "student_right",
        [
            ("BRIAN_ONCE_PIN", "BRIAN_SPEED_PIN"),
            ("once.sha256", "speed.sha256"),
            ("produce_once_check --legion", "produce_speed_check"),
            ("produce_once_live", "produce_speed_live"),
        ],
    )
    update(
        scripts / "student_deploy.py",
        [
            (
                "打开单次上抛窗口，G 触发一次",
                "打开速度约束 PPO 真机窗口，每件按 G 确认",
            ),
        ],
    )
    update(
        scripts / "student_policy_bridge.py",
        [
            ('"produce_once"', '"produce_speed_real"'),
            ('"produce_incline_03"', '"produce_speed/edges"'),
            ('"produce_30x40"', '"produce_20x30"'),
            (
                digest(ROOT / "outputs/produce_incline_03/selected.npz"),
                digest(ROOT / "outputs/produce_speed/edges/selected.npz"),
            ),
            (
                '        target = list(request["target"])',
                (
                    "        if max(map(abs, state.qd)) >= 5.0:\n"
                    '            raise ValueError("实测关节速度达到 5 rad/s，停止下发")\n'
                    '        target = list(request["target"])'
                ),
            ),
        ],
    )
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(files)))
    verify(ROOT, manifest.name)
    print("Speed pin", digest(manifest))


if __name__ == "__main__":
    assemble()
