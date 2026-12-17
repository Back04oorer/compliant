"""Build a separate Legion r8 from the verified r7 runtime and the continuous pick loop."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r7"
PIN = "a63cb259a64109eabc06bc8f49093b666631ab7c4513e2e3c7b1af6cd4e4bd00"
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
            raise ValueError(f"{path} unexpected r7 text {old}")
        data = data.replace(old, new)
    path.write_text(data)


def assemble():
    if (
        digest(BASE / "speed.sha256") != PIN
        or digest(BASE / "outputs/produce_arc65/selected.npz") != ARC
    ):
        raise ValueError("r7 base or low-arc checkpoint mismatch")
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
            ("produce_arc65_check", "produce_refeed_check"),
            ("produce_speed_live", "produce_refeed_live"),
        ],
    )
    edit(
        scripts / "student_deploy.py",
        [
            (
                "r7 低弧线 PPO 真机窗口（−Y），每件按 G 确认",
                "r8 连续低弧线 PPO 窗口（−Y），G 开始持续循环，空区暂停，补料撤手后再按 G",
            ),
        ],
    )
    edit(
        scripts / "student_policy_bridge.py",
        [
            (
                'variant="produce_arc65_r7"',
                'variant="produce_refeed_r8", empty_mode="manual_resume"',
            ),
        ],
    )
    paths = old | new
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("r8", len(paths), "files", digest(manifest))


if __name__ == "__main__":
    assemble()
