"""Build a separate, pinned TopCam experiment without editing the installed candidates."""
import argparse
import hashlib
from pathlib import Path
import shutil
from subprocess import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = Path("sim/piper_fast_grasp")
BASE = Path("outputs/topcam_fp_center_20x30_02_100hz")
CANDIDATE = Path("outputs/topcam_fp_compliant_08_100hz")
OBSERVER = Path("outputs/pose_student/legion_observer_08/aug05c3/observer.pt")
BASE_SHA = "154355dc26e76b0253e1edc81d5e3bc46fedb88603cad8a24639ae7d18a2cb6c"
V7_SHA = "7bf1a998c2660700d37aa44974551d74c6ea371938d32faf33d7ed0590ea8eea"
TUI_SHA = "bf7b721d9bd4f5202dceed65d6003740a4f3273b0372eed31483cce0e0cfbe90"
EXTERNAL = ("dual_arm_teleop/", ".foundationpose/", "data/", "config/", "sim/assets/")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(p, sha):
    if digest(p) != sha:
        raise ValueError(f"Unexpected input {p}")


def manifest(p, sha):
    require(p, sha)
    return {name: checksum for checksum, name in (line.split() for line in p.read_text().splitlines())}


def copy(src, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(src, dest)


def build(legion, v7, out):
    out.mkdir(parents=True, exist_ok=False)
    bundle = out/CANDIDATE
    center = manifest(legion/BASE/"topcam.sha256", BASE_SHA)
    files = manifest(v7/"v7.sha256", V7_SHA)
    # Share only site-owned assets, calibration and ROS. Never copy local.env.
    inherited = {p: sha for p, sha in center.items() if p.startswith(EXTERNAL)}
    for path, sha in files.items():
        if path.startswith(("sim/", "runtime/", "outputs/mit_sysid/")) or path.endswith((
                "/compliant_duration_07/train/soft_012.pt", "/topcam_center_20x30_02/fit/student.pt")):
            require(v7/path, sha)
            copy(v7/path, bundle/path)
    for path, sha in center.items():
        if path in inherited:
            continue
        if path.startswith("scripts/"):
            local = legion/BASE/path
            copy(local if local.exists() else ROOT/path, bundle/path)
        require(bundle/path, sha)
    for name in ("legion_data.py", "legion_observer.py", "legion_audit.py"):
        copy(ROOT/P/name, bundle/P/name)
    copy(ROOT/OBSERVER, bundle/OBSERVER)
    copy(HERE/"controller.py", bundle/P/"legion_live.py")
    copy(HERE/"results.py", bundle/"scripts/legion_results.py")
    run(["patch", "-p1", "--batch", "--fuzz=0", "-i", HERE/"legion.patch"], cwd=bundle, check=True)
    checks = {**inherited, **{str(p.relative_to(bundle)): digest(p)
                              for p in bundle.rglob("*") if p.is_file()}}
    path = bundle/"topcam.sha256"
    path.write_text("".join(f"{sha}  {name}\n" for name,sha in sorted(checks.items())))
    copy(path, out/"config/candidates/legion-topcam-compliant-08.sha256")
    require(legion/"tui", TUI_SHA)
    copy(legion/"tui", out/"tui")
    run(["patch", "-p1", "--batch", "--fuzz=0", "-i", HERE/"tui.patch"], cwd=out, check=True)
    text = (out/"tui").read_text()
    if text.count("LEGION_SHA256") != 1:
        raise ValueError("Missing TUI pin")
    (out/"tui").write_text(text.replace("LEGION_SHA256", digest(path)))
    run(["bash", "-n", out/"tui"], check=True)
    run(["bash", "-n", bundle/"scripts/student_right"], check=True)
    print(digest(path), digest(out/"tui"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("legion", type=Path)
    cli.add_argument("v7", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    build(a.legion, a.v7, a.out)
