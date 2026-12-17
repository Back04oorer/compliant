"""Legion r19 -> r20 menu switch. Only fake launchers are used in menu tests."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BRIAN = Path.home() / "Brian"
REPO = BRIAN / "compliant"
OLD = "produce-speed-real-20261217-r19-1Jglfw"
NEW = "produce-speed-real-20261217-r20-oqiYpl"
OLD_PIN = "2698290b50b0405f2e7b70dd084fe9583d85fda7a78a90f312ebed361b0a854a"
NEW_PIN = "2e0d98cbec34a8f440447c8131d057f87f5ef2e6b8dcdc0f31dbac2f54ac72bb"
FILES = ("tests/test_produce_tui.py", "tui")
PRIOR = {
    "tui": "154f13e653709b327933773f4e7acd1bdb3f52c05177d0772a92d633e94fdd33",
    "tests/test_produce_tui.py": "435b6b7523e65fd6771095c0385da7b3a5167cb881c86d580218c73c2cefa28f",
}
MANIFEST = "config/candidates/legion-hz200-r20-tui-20261217.sha256"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def updated(src, menu):
    if OLD not in src or OLD_PIN not in src:
        raise ValueError("missing r19 path or manifest pin")
    new = src.replace(OLD, NEW).replace(OLD_PIN, NEW_PIN).replace("r19", "r20")
    if menu:
        return new.replace(
            "r20 · 平滑下探", "r20 · 200 Hz · 反馈延迟补偿 · 平滑下探"
        ).replace("r20 真机连续低弧线", "r20 目标 200 Hz，真机连续低弧线")
    return new.replace(
        'assert "4. 真机连续低弧线 r20" in out',
        'assert "4. 真机连续低弧线 r20 · 200 Hz · 反馈延迟补偿" in out',
    )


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
    for name, pin in ((OLD, OLD_PIN), (NEW, NEW_PIN)):
        root = BRIAN / name
        if digest(root / "speed.sha256") != pin:
            raise RuntimeError(name)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "speed.sha256"], cwd=root, check=True
        )
    if (REPO / MANIFEST).exists():
        raise FileExistsError(MANIFEST)
    backup = Path(tempfile.mkdtemp(prefix="tui-produce-r20-", dir=BRIAN / ".backups"))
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
        for p in FILES:
            os.replace(stage / p, REPO / p)
        with (REPO / MANIFEST).open("x") as f:
            f.write(manifest)
        test(REPO)
        subprocess.run(["sha256sum", "-c", MANIFEST], cwd=REPO, check=True)
        print(manifest)
        for line in (REPO / "tui").read_text().splitlines():
            if "4. 真机连续" in line or "local speed" in line:
                print(line)


if __name__ == "__main__":
    switch()
