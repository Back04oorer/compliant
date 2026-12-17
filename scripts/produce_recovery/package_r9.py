"""Build a separate Legion r9 from the verified r8 runtime and the learned recovery actor."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r8"
PIN = "39b66c1d8d20b6ffe107c153c925ea6c71240c2b84f9bd1fc455bba7582ad531"
ARC = "5a143b9d92fc94924f9770f83e53fa4c522582d4acc2a2811800d05328d79845"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, manifest):
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    return {Path(line[66:]) for line in (root / manifest).read_text().splitlines()}


def edit(path, changes):
    data = path.read_text()
    for old, new in changes:
        if data.count(old) != 1:
            raise ValueError(f"{path} unexpected r8 text {old}")
        data = data.replace(old, new)
    path.write_text(data)


def assemble():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(BASE / "outputs/produce_arc65/selected.npz") != ARC
    ):
        raise ValueError("r8 base or low-arc checkpoint mismatch")
    old = verify(BASE, "speed.sha256")
    new = verify(ROOT, "inputs.sha256") | {Path("inputs.sha256")}
    for path in old - new:
        dest = ROOT / path
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / path, dest)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    scripts = ROOT / "scripts"
    edit(
        scripts / "student_right",
        [
            ("produce_refeed_check", "produce_recovery_check"),
            ("produce_refeed_live", "produce_recovery_live"),
        ],
    )
    edit(
        scripts / "student_deploy.py",
        [
            (
                "r8 连续低弧线 PPO 窗口（−Y），G 开始持续循环，空区暂停，补料撤手后再按 G",
                "r9 连续低弧线（−Y），PPO 自主重抓，G 启动循环，空区暂停，补料撤手后再按 G",
            ),
        ],
    )
    edit(
        scripts / "student_policy_bridge.py",
        [
            (
                'variant="produce_refeed_r8"',
                'variant="produce_recovery_r9", recovery="produce_recovery/policy", range_model="produce_recovery/range", trim_model="produce_recovery/trim"',
            ),
            ('workspace="produce_20x30"', 'workspace="produce_30x30"'),
        ],
    )
    edit(
        ROOT / "sim/piper_fast_grasp/produce_speed_real.py",
        [
            (
                "from .produce_rhythm import CENTER, HALF, swings",
                "from .produce_rhythm import swings\nCENTER=np.array([-.41,-.015])\nHALF=np.array([.15,.15])",
            ),
            ("Check 20 x 30 cm", "Check 30 x 30 cm"),
        ],
    )
    paths = old | new
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("r9", len(paths), "files", digest(manifest))


if __name__ == "__main__":
    assemble()
