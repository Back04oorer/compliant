"""Legion r24 camera update menu switch. Only fake launchers are used in menu tests."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BRIAN = Path.home() / "Brian"
REPO = BRIAN / "compliant"
OLD = "produce-speed-real-20261217-r24-PyEyB5"
NEW = "produce-speed-real-20261217-r24-PyEyB5-vis-xwv7qyd5"
OLD_PIN = "c3844fd5ed8a732650ab1308750e6be7f720a155805d55f02b48585b9695de24"
NEW_PIN = "bceeffeb5bfbdde75ddf4899f7cae803310a31441982338dfbe275923477752a"
PREVIEW = "produce-fp-20261217-depth"
NEW_PREVIEW = "produce-fp-20261217-depth-vis-d87596zu"
PREVIEW_PIN = "2c06f9529a60e63a7f2cb65c9633c548c12009e9f8bd039e891cd89e9a40b33a"
NEW_PREVIEW_PIN = "e650e58cffb8a7251f958ea2168bd0c953d139250b72fab14750ed117714a88b"
FP_MANIFEST = "config/candidates/legion-produce-fp-20261216.sha256"
FILES = ("tests/test_produce_tui.py", "tui")
PRIOR = {
    "tui": "9e3f8e04a43765aca5fed00181fd182bab01588a287edf231b57a6d60f3ad5e6",
    "tests/test_produce_tui.py": "e6c27b712c658bf4b1141a563e76394781ac988f0884e104cc014d60be0370b4",
}
MANIFEST = "config/candidates/legion-occlusion-r24-tui-20261217.sha256"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def updated(src, menu):
    if any(s not in src for s in (OLD, OLD_PIN, PREVIEW)):
        raise ValueError("missing pinned paths")
    new = src.replace(OLD, NEW).replace(OLD_PIN, NEW_PIN).replace(PREVIEW, NEW_PREVIEW)
    if menu:
        new = new.replace("显示追踪 ID 和 2D 原因", "显示追踪 ID 和 2D 原因 · 遮挡追踪")
        new = new.replace(" · 异步视觉 · 香蕉", " · 异步视觉 · 遮挡追踪 · 香蕉")
        new = new.replace(
            "同 ID 也要重新确认",
            "PARTIAL 和 OCCLUDED 不提供抓取位姿。同 ID 也要重新确认",
        )
    else:
        new = new.replace(
            'assert "回收会经过工作区上方" in out',
            'assert "遮挡追踪" in out and "PARTIAL 和 OCCLUDED" in out\n    assert "回收会经过工作区上方" in out',
        )
    return new


def test(root):
    subprocess.run(["bash", "-n", "tui"], cwd=root, check=True)
    subprocess.run(
        [
            "/usr/bin/python3",
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            FILES[0],
        ],
        cwd=root,
        check=True,
    )


def switch():
    for p in FILES:
        if digest(REPO / p) != PRIOR[p]:
            raise RuntimeError("Legion menu changed: " + p)
    for name, pin in ((PREVIEW, PREVIEW_PIN), (NEW_PREVIEW, NEW_PREVIEW_PIN)):
        root = BRIAN / name
        if digest(root / FP_MANIFEST) != pin:
            raise RuntimeError(name)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", FP_MANIFEST], cwd=root, check=True
        )
    for name, pin in ((OLD, OLD_PIN), (NEW, NEW_PIN)):
        root = BRIAN / name
        if digest(root / "speed.sha256") != pin:
            raise RuntimeError(name)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "speed.sha256"], cwd=root, check=True
        )
    if (REPO / MANIFEST).exists():
        raise FileExistsError(MANIFEST)
    backup = Path(tempfile.mkdtemp(prefix="tui-occlusion-r24-", dir=BRIAN / ".backups"))
    print("backup", backup, flush=True)
    with tempfile.TemporaryDirectory(dir=backup) as work:
        stage = Path(work)
        for folder in (stage, backup):
            (folder / "tests").mkdir()
            for p in FILES:
                shutil.copy2(REPO / p, folder / p)
        for p in FILES:
            (stage / p).write_text(updated((stage / p).read_text(), p == "tui"))
        test(stage)
        manifest = "".join(f"{digest(stage / p)}  {p}\n" for p in FILES)
        for p in FILES:
            if digest(REPO / p) != PRIOR[p] or digest(backup / p) != PRIOR[p]:
                raise RuntimeError("menu changed during preflight")
        replaced = []
        try:
            for p in FILES:
                os.replace(stage / p, REPO / p)
                replaced.append(p)
            test(REPO)
            with (REPO / MANIFEST).open("x") as f:
                f.write(manifest)
            subprocess.run(["sha256sum", "-c", MANIFEST], cwd=REPO, check=True)
        except Exception:
            for p in reversed(replaced):
                shutil.copy2(backup / p, stage / p)
                os.replace(stage / p, REPO / p)
            raise
        print(manifest)
        for line in (REPO / "tui").read_text().splitlines():
            if "遮挡追踪" in line or "local speed" in line or NEW_PREVIEW in line:
                print(line)


if __name__ == "__main__":
    switch()
