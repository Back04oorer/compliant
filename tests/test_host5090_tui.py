"""Run the 5090 menu against a private deployment with no hardware drivers."""

from pathlib import Path
import shutil
import subprocess


def fake_host(base):
    repo = base / "compliant"
    host = repo / "scripts/host5090"
    host.mkdir(parents=True)
    (repo / "dual_arm_teleop").mkdir()
    shutil.copy2(Path(__file__).resolve().parents[1] / "tui", repo / "tui")
    release = base / "nero-5090/r24"
    driver = release / "source/compliant/dual_arm_teleop"
    driver.mkdir(parents=True)
    (release.parent / "current").symlink_to(release.name)
    run = host / "run"
    run.write_text(
        '#!/bin/bash\n'
        'echo "TEST $1 $PWD $2 ${3:-} ${BRIAN_SPEED_PIN:-}"\n'
    )
    run.chmod(0o755)
    # Activation must stay on the host. Both the driver and systemctl are inert.
    (driver / "teleop").write_text('#!/bin/sh\necho "NATIVE $*"\n')
    (driver / "teleop").chmod(0o755)
    (base / "systemctl").write_text("#!/bin/sh\nexit 3\n")
    (base / "systemctl").chmod(0o755)
    return repo, release, driver


def menu(repo, keys):
    return subprocess.run(
        [repo / "tui"], input=keys, text=True, capture_output=True,
        env={"PATH": f"{repo.parent}:/usr/bin:/bin", "HOME": str(repo.parent)},
        timeout=5,
    )


def test_pinned_host_routes(tmp_path):
    repo, release, driver = fake_host(tmp_path)
    result = menu(repo, "1\n3\n4\n1\n2\nb\n6\n8\n4\nb\nq\n")
    assert result.returncode == 0, result.stderr
    assert "NATIVE right activate" in result.stdout
    lines = [line for line in result.stdout.splitlines() if line.startswith("TEST ")]
    prefix = f"TEST {release} {driver} "
    assert len(lines) == 5
    assert lines[0].startswith(prefix + "../.foundationpose/preview ")
    assert lines[1].startswith(prefix + "bash -c ")
    assert lines[2].startswith(prefix + "../scripts/nero_next record ")
    assert lines[3].startswith(prefix + str(repo / "scripts/host5090/calibration"))
    assert lines[4].startswith(prefix + "../../produce-speed-real-20261217-r24-")
    assert lines[4].endswith("deploy bceeffeb5bfbdde75ddf4899f7cae803310a31441982338dfbe275923477752a")


def test_broken_deployment_cannot_fall_back_to_training_tree(tmp_path):
    repo, release, _ = fake_host(tmp_path)
    release.rename(release.with_name("moved"))
    result = menu(repo, "q\n")
    assert result.returncode != 0 and "TEST " not in result.stdout
