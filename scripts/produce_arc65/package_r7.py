"""Build a separate Legion r7 from the verified r6 runtime and exact low-arc inputs."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r6"
PIN = "40706170641179e09919c998a2af0e272d303f664090506e7d75364f1d896753"
R6 = "7525f180b8ed5c64af80be684b5197d79cb9b83d4bbaacf5be521822da9245da"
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
            raise ValueError(f"{path} unexpected r6 text {old}")
        data = data.replace(old, new)
    path.write_text(data)


def assemble():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(ROOT / "outputs/produce_arc65/selected.npz") != ARC
    ):
        raise ValueError("r6 base or low-arc checkpoint mismatch")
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
    edit(scripts / "student_right", [("produce_side_check", "produce_arc65_check")])
    edit(scripts / "student_deploy.py", [("r6 横抛 PPO", "r7 低弧线 PPO")])
    edit(
        ROOT / "sim/piper_fast_grasp/produce_speed_live.py",
        [
            (
                "from .produce_side_real import LiveSide",
                "from .produce_arc65_real import LiveArc",
            ),
            ("actor = LiveSide.trained()", "actor = LiveArc.trained()"),
            ("r6 SIDE PPO -Y", "r7 ARC PPO -Y"),
            ("REAL r6 -Y", "REAL r7 -Y"),
            ("真机横抛 r6", "真机低弧线 r7"),
        ],
    )
    edit(
        scripts / "student_policy_bridge.py",
        [
            ("produce_side_r6", "produce_arc65_r7"),
            ("produce_side/selected", "produce_arc65/selected"),
            (R6, ARC),
        ],
    )
    paths = old | new
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("r7", len(paths), "files", digest(manifest))


if __name__ == "__main__":
    assemble()
