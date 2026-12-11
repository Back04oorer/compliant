import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("arm_mode,dims", [("single", (14, 7)), ("bimanual", (28, 14))])
@pytest.mark.parametrize("image_size", [None, 256])
def test_act_fields_and_defaults(tmp_path, arm_mode, dims, image_size):
    (tmp_path / "meta").mkdir()
    features = {"observation.state": {"shape": [dims[0]]}, "action": {"shape": [dims[1]]}}
    for key in ("observation.image", "observation.left_wrist_image", "observation.right_wrist_image"):
        features[key] = {"shape": [320, 640, 3], "names": ["height", "width", "channels"]}
    features["observation.fastfs_depth_image"] = {"shape": [320, 640]}
    (tmp_path / "meta/info.json").write_text(json.dumps({"features": features}))
    args = SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", arm_mode=arm_mode,
                           steps=80000, batch_size=16, smoke=False, image_size=image_size)
    command = load("train_act").build_command(args)
    assert "--steps=80000" in command and "--batch_size=16" in command
    assert "--policy.use_amp=true" in command
    fields = json.loads(next(c.split("=", 1)[1] for c in command if c.startswith("--policy.input_features=")))
    assert "observation.fastfs_depth_image" not in fields
    assert ("observation.left_wrist_image" in fields) == (arm_mode == "bimanual")
    expected_shape = [3, image_size, image_size] if image_size else [3, 320, 640]
    assert fields["observation.image"]["shape"] == expected_shape
    if image_size:
        assert command[1] == str(ROOT / "scripts/lerobot_train_rgb_act.py")
        assert "--image-size=256" in command


def test_act_launch_enables_bf16(tmp_path, monkeypatch, capsys):
    mod = load("train_act")
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    monkeypatch.setattr(mod, "build_command", lambda args: command)
    monkeypatch.setattr(sys, "argv", ["train_act", "--dataset", str(tmp_path),
                                     "--output", str(tmp_path / "out"), "--arm-mode", "bimanual"])
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
    monkeypatch.setenv("BF16_TEST_INHERITED", "present")
    launches = []
    monkeypatch.setattr(mod.subprocess, "call", lambda cmd, **kwargs: launches.append((cmd, kwargs)) or 0)
    assert mod.main() == 0
    cmd, kwargs = launches[0]
    assert cmd == command
    assert kwargs["env"]["ACCELERATE_MIXED_PRECISION"] == "bf16"
    assert kwargs["env"]["BF16_TEST_INHERITED"] == "present"
    assert "ACCELERATE_MIXED_PRECISION=bf16" in capsys.readouterr().out


@pytest.mark.parametrize('action,package', [('preview', 'agx_arm_description'), ('plan', 'agx_arm_moveit'),
                                             ('robot', 'agx_arm_ctrl')])
def test_nero_default_entrypoints_are_preview_only(action, package):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/piper.py'), action],
                            check=True, capture_output=True, text=True)
    assert f'ros2 launch {package} ' in result.stdout
    assert 'arm_type:=nero effector_type:=agx_gripper' in result.stdout
    assert 'PREVIEW ONLY' in result.stdout
    if action == 'robot':
        assert 'namespace:=right can_port:=can_right auto_enable:=false' in result.stdout


def test_nero_driver_requires_reviewed_config(tmp_path):
    path = tmp_path / 'hardware.json'
    path.write_text(json.dumps(dict(arm_type='nero', robot_left_can='can0', hardware_reviewed=False)))
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/nero.py'), 'robot', '--side', 'left',
                             '--config', str(path), '--execute'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'hardware_reviewed' in result.stderr


def test_nero_description_contains_arm_gripper_and_local_geometry():
    base = ROOT / 'sim/assets/agx_arm_description'
    robot = ET.parse(base / 'nero_with_gripper.urdf').getroot()
    assert [j.get('name') for j in robot.findall("joint[@type='revolute']")] == [f'joint{i}' for i in range(1, 8)]
    gripper = robot.find("joint[@name='gripper']")
    assert float(gripper.find('limit').get('upper')) == .1
    fingers = [robot.find(f"joint[@name='gripper_joint{i}']/mimic") for i in (1, 2)]
    assert [(f.get('joint'), float(f.get('multiplier'))) for f in fingers] == [('gripper', .5), ('gripper', -.5)]
    for mesh in robot.iter('mesh'):
        assert (base / mesh.get('filename').removeprefix('package://agx_arm_description/')).is_file()
