"""Stage a new Legion package alongside the pinned r4 without touching live processes."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r4"
PIN = "f2b7b5a51816ce99c1e8142b837f1c15502771e9d7a2821603f1275b5e78b60a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, name):
    subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=folder, check=True)
    return {Path(line[66:]) for line in (folder / name).read_text().splitlines()}


def edit(file, changes):
    body = file.read_text()
    for before, after in changes:
        if body.count(before) != 1:
            raise ValueError((file, before))
        body = body.replace(before, after)
    file.write_text(body)


def assemble():
    if digest(BASE / "speed.sha256") != PIN:
        raise RuntimeError("r4 checksum mismatch")
    new = verify(ROOT, "inputs.sha256")
    old = verify(BASE, "speed.sha256")
    for p in old - new:
        dest = ROOT / p
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(BASE / p, dest)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    for name in ["check", "live"]:
        edit(
            ROOT / f"sim/piper_fast_grasp/produce_speed_{name}.py",
            [
                (
                    "from .produce_banana import Banana",
                    "from .produce_uplift import Uplift",
                ),
                ("actor = Banana()", "actor = Uplift()"),
            ],
        )
    sha = digest(ROOT / "outputs/toss_audit/selected.npz")
    edit(
        ROOT / "scripts/student_policy_bridge.py",
        [
            ('variant="produce_banana_r4"', 'variant="produce_uplift_r5"'),
            ('policy="produce_speed/edges"', 'policy="toss_audit/selected"'),
            (
                'swing_sha256="9defbe5d02e9d94dc67e89bdce44c437949b977850516270b0e583d636d2c6ed"',
                f'swing_sha256="{sha}"',
            ),
        ],
    )
    manifest = ROOT / "speed.sha256"
    manifest.write_text(
        "".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(old | new))
    )
    verify(ROOT, manifest.name)
    print("r5", digest(manifest))


if __name__ == "__main__":
    assemble()
