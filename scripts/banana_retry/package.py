"""Build a separate candidate on Legion using the verified r3 release."""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Brian/produce-speed-real-20261216-r3"
PIN = "79d4c27af10b3f88544ea62fa7d33d4b8b949f351fa3230bc185ea0c67413eb9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, name):
    subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=folder, check=True)
    return [Path(line[66:]) for line in (folder / name).read_text().splitlines()]


def assemble():
    if digest(BASE / "speed.sha256") != PIN:
        raise RuntimeError("r3 mismatch")
    paths = verify(ROOT, "inputs.sha256")
    for p in verify(BASE, "speed.sha256"):
        dest = ROOT / p
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / p, dest)
        paths.append(p)
    mesh = Path("sim/assets/agx_arm_description/agx_arm_urdf")
    (ROOT / mesh).symlink_to(
        (BASE / mesh).resolve(strict=True), target_is_directory=True
    )
    for name in ("live", "check"):
        p = ROOT / f"sim/piper_fast_grasp/produce_speed_{name}.py"
        text = p.read_text()
        if text.count("actor = Measured()") != 1:
            raise RuntimeError(name)
        text = text.replace("Measured, ", "").replace(
            "from .produce_speed_real import",
            "from .produce_banana import Banana\nfrom .produce_speed_real import",
        )
        p.write_text(text.replace("actor = Measured()", "actor = Banana()"))
    p = ROOT / "scripts/student_policy_bridge.py"
    code = p.read_text()
    if 'variant="produce_speed_real"' not in code:
        raise RuntimeError(p)
    sha = digest(ROOT / "outputs/banana_retry/selected.npz")
    p.write_text(
        code.replace(
            'variant="produce_speed_real"',
            f'variant="produce_banana_r4", banana_sha256="{sha}"',
        )
    )
    manifest = ROOT / "speed.sha256"
    manifest.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in sorted(paths)))
    verify(ROOT, manifest.name)
    print("Speed pin", digest(manifest))


if __name__ == "__main__":
    assemble()
