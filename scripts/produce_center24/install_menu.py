"""Legion r21 -> r24 menu switch. Only fake launchers are used in menu tests."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BRIAN = Path.home() / "Brian"
REPO = BRIAN / "compliant"
OLD = "produce-speed-real-20261217-r21-xbudsv"
NEW = "produce-speed-real-20261217-r24-PyEyB5"
OLD_PIN = "dd8b6420987602a8448149880dda1725890d831b3988786fe15ad18b21ab627f"
NEW_PIN = "c3844fd5ed8a732650ab1308750e6be7f720a155805d55f02b48585b9695de24"
FILES = ("tests/test_produce_tui.py", "tui")
PRIOR = {
    "tui": "e0d228bc42c47f615b17ea5b6ea71411b1832d6b9325e998f6d15184a41c7488",
    "tests/test_produce_tui.py": "3489a07e3e5357e305002ca57179d3589e316c5f81d44f59bdd8e8405361ac25",
}
MANIFEST = "config/candidates/legion-center-r24-tui-20261217.sha256"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def updated(src, menu):
    if OLD not in src or OLD_PIN not in src:
        raise ValueError("missing r21 path or manifest pin")
    new = src.replace(OLD, NEW).replace(OLD_PIN, NEW_PIN).replace("r21", "r24")
    new = (
        new.replace(" · 抛后缓收", "")
        .replace("抛后缓收", "PPO 高位回收")
        .replace("平滑下探 · 减少离手再碰", "PPO 下探 · 闭爪反馈")
        .replace(
            "r24 · 200 Hz · +Y 中段扩区", "r24 · 200 Hz · PPO 高位回收 · +Y 中段扩区"
        )
    )
    if menu:
        new = new.replace(
            "r24 目标 200 Hz，真机连续低弧线",
            "r24 目标 200 Hz，PPO 抛后高位回收，真机连续低弧线",
        )
        new = new.replace("仍可能离手后碰爪", "回收会经过工作区上方，仍可能离手后碰爪")
    else:
        new = new.replace(
            'assert "闭爪试提" in out',
            'assert "回收会经过工作区上方" in out\n    assert "闭爪试提" in out',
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
    for name, pin in ((OLD, OLD_PIN), (NEW, NEW_PIN)):
        root = BRIAN / name
        if digest(root / "speed.sha256") != pin:
            raise RuntimeError(name)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "speed.sha256"], cwd=root, check=True
        )
    if (REPO / MANIFEST).exists():
        raise FileExistsError(MANIFEST)
    backup = Path(tempfile.mkdtemp(prefix="tui-produce-r24-", dir=BRIAN / ".backups"))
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
            if "4. 真机连续" in line or "local speed" in line:
                print(line)


if __name__ == "__main__":
    switch()
