"""Legion r20 -> r21 menu switch. Only fake launchers are used in menu tests."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BRIAN = Path.home() / "Brian"
REPO = BRIAN / "compliant"
OLD = "produce-speed-real-20261217-r20-oqiYpl"
NEW = "produce-speed-real-20261217-r21-xbudsv"
OLD_PIN = "2e0d98cbec34a8f440447c8131d057f87f5ef2e6b8dcdc0f31dbac2f54ac72bb"
NEW_PIN = "dd8b6420987602a8448149880dda1725890d831b3988786fe15ad18b21ab627f"
FILES = ("tests/test_produce_tui.py", "tui")
PRIOR = {
    "tui": "e97443e40ae8ce005ebabc133d0696aba8537d3396d8ff14ea3433401e2bc8eb",
    "tests/test_produce_tui.py": "4473cd980924f4ae5ccbc099a3afc44264f14ea26a6293f0504615d0c9cae027",
}
MANIFEST = "config/candidates/legion-reach-r21-tui-20261217.sha256"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def updated(src, menu):
    if OLD not in src or OLD_PIN not in src:
        raise ValueError("missing r20 path or manifest pin")
    new = src.replace(OLD, NEW).replace(OLD_PIN, NEW_PIN).replace("r20", "r21")
    if menu:
        new = new.replace(
            "r21 · 200 Hz · 反馈延迟补偿", "r21 · 200 Hz · +Y 中段扩区 · 反馈延迟补偿"
        )
        new = new.replace(
            "30×30 cm 内水平半径 ≤55 cm", "原 30×30 cm 加 12×5 cm 中段，水平半径 ≤55 cm"
        )
        new = new.replace(
            "30×30 cm 与基座水平半径 55 cm 的交集",
            "原区加 +Y 中段，基座 X −48 至 −36 cm，Y +13.5 至 +18.5 cm，水平半径 ≤55 cm",
        )
        if "12×5 cm" not in new or "−36 cm" not in new:
            raise ValueError("unexpected menu")
        return new
    return new.replace(
        'assert "4. 真机连续低弧线 r21 · 200 Hz · 反馈延迟补偿" in out',
        'assert "4. 真机连续低弧线 r21 · 200 Hz · +Y 中段扩区 · 反馈延迟补偿" in out and "12×5 cm" in out and "−36 cm" in out',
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
    backup = Path(tempfile.mkdtemp(prefix="tui-produce-r21-", dir=BRIAN / ".backups"))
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
