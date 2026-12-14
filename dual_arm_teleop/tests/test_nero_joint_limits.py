"""Keep the teleop gravity model and NERO driver on the same angle limits."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET


class NeroJointLimitsTest(unittest.TestCase):
    def test_urdf_matches_sdk_radians(self):
        root = Path(__file__).resolve().parents[1]
        paths = [root / "agx_arm_urdf"]
        installed = root / "install/agx_arm_urdf/share/agx_arm_urdf"
        if installed.exists():
            paths.append(installed)
        expected = ROBOT_JOINT_LIMIT_PRESET["nero"]
        for package in paths:
            model = ET.parse(package / "nero/urdf/nero_description.urdf")
            joints = model.findall("./joint[@type='revolute']")
            self.assertCountEqual([j.get("name") for j in joints], expected.keys())
            for joint in joints:
                name = joint.get("name")
                with self.subTest(package=package, joint=name):
                    limit = joint.find("limit")
                    self.assertIsNotNone(limit)
                    values = [float(limit.get(k)) for k in ("lower", "upper")]
                    self.assertEqual(values, list(expected[name]))


if __name__ == "__main__":
    unittest.main()
