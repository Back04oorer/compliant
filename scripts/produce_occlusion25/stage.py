"""Build isolated read-only preview and r24 packages from verified local installs."""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

BRIAN = Path.home() / "Brian"
PREVIEW = "produce-fp-20261217-depth"
PREVIEW_PIN = "2c06f9529a60e63a7f2cb65c9633c548c12009e9f8bd039e891cd89e9a40b33a"
PREVIEW_MANIFEST = "config/candidates/legion-produce-fp-20261216.sha256"
REAL = "produce-speed-real-20261217-r24-PyEyB5"
REAL_PIN = "c3844fd5ed8a732650ab1308750e6be7f720a155805d55f02b48585b9695de24"
CAMERA = "sim/piper_fast_grasp/produce_camera.py"
COMMON = (
    "sim/piper_fast_grasp/produce_vision.py",
    "sim/piper_fast_grasp/produce_occlusion.py",
    "sim/piper_fast_grasp/produce_tabletop.py",
)
ASYNC = "scripts/produce_directness/vision.py"


def r24_camera(source):
    for old, new in (
        (
            "outside = np.mean((np.abs(cloud[:, :2]-CENTER) > HALF).any(1)) > .05",
            "from scripts.produce_wrist.bounds import clipped\n            outside = clipped(mask)",
        ),
        (
            "[self.zone], True, (215, 215, 215), 1",
            "[self.zone], True, (240, 220, 0), 2",
        ),
    ):
        if source.count(old) != 1:
            raise ValueError("camera packaging mismatch")
        source = source.replace(old, new)
    return source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root, manifest):
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)


def stage(preview):
    if preview:
        old, pin, manifest, link = (
            PREVIEW,
            PREVIEW_PIN,
            PREVIEW_MANIFEST,
            "sim/assets/agx_arm_description",
        )
    else:
        old, pin, manifest, link = (
            REAL,
            REAL_PIN,
            "speed.sha256",
            "sim/assets/agx_arm_description/agx_arm_urdf",
        )
    base = BRIAN / old
    if digest(base / manifest) != pin:
        raise ValueError(old)
    check(base, manifest)
    files = {line[66:] for line in (base / manifest).read_text().splitlines()}
    dest = Path(tempfile.mkdtemp(prefix=old + "-vis-", dir=BRIAN))
    for file in files:
        if Path(file).is_absolute() or ".." in Path(file).parts:
            raise ValueError(file)
        (dest / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / file, dest / file)
    (dest / link).symlink_to((base / link).resolve(strict=True))
    (dest / manifest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base / manifest, dest / manifest)
    check(dest, manifest)
    for file in COMMON + (() if preview else (ASYNC,)):
        shutil.copyfile(file, dest / file)
        files.add(file)
    src = Path(CAMERA).read_text()
    (dest / CAMERA).write_text(src if preview else r24_camera(src))
    (dest / manifest).write_text(
        "".join(f"{digest(dest / p)}  {p}\n" for p in sorted(files))
    )
    check(dest, manifest)
    print(dest.name, digest(dest / manifest), flush=True)


if __name__ == "__main__":
    stage(True)
    stage(False)
