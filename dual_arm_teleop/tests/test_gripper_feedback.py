import math
import struct
import unittest
from types import SimpleNamespace

from agx_arm_ctrl.effector.agx_gripper import AgxGripperWrapper
from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import Codec
from pyAgxArm.protocols.can_protocol.msgs.effector.agx_gripper.default import (
    ArmMsgFeedbackGripper,
    ArmMsgGripperCtrl,
)


class GripperFeedbackTest(unittest.TestCase):
    def test_command_echo_preserves_units_and_is_independent_of_measured_width(self):
        codec = Codec()
        feedback = ArmMsgFeedbackGripper()
        codec.decode_2A8_gripper(feedback, bytearray(struct.pack(">ihBB", 6200, 25, 0x40, 0)))
        command = ArmMsgGripperCtrl()
        effector = SimpleNamespace(
            get_gripper_status=lambda: SimpleNamespace(msg=feedback, hz=125.0, timestamp=1.0),
            get_gripper_ctrl_states=lambda: SimpleNamespace(msg=command, hz=20.0, timestamp=2.0),
        )
        wrapper = AgxGripperWrapper(None)
        wrapper._effector = effector
        wrapper._initialized = True

        for code, raw, mode, position in ((1, 10000, "width", 0.01), (5, 42000, "angle", 42.0)):
            with self.subTest(mode=mode):
                codec.decode_159_gripper_ctrl(command, bytearray(struct.pack(">ihBB", raw, 500, code, 0)))
                echo = wrapper.get_ctrl_states()
                self.assertEqual(echo.mode, mode)
                self.assertAlmostEqual(echo.position, position)
                self.assertEqual(echo.status_code, code)
                self.assertAlmostEqual(echo.force, 0.5)
                if mode == "width":
                    self.assertAlmostEqual(echo.width, position)
                else:
                    self.assertTrue(math.isnan(echo.width))
                self.assertAlmostEqual(wrapper.get_status().width, 0.0062)


if __name__ == "__main__":
    unittest.main()
