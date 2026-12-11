"""Expand the installed launch description without starting the CAN drivers."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from piper_nero_teleop import teleop_launch_common


class DualLaunchTest(unittest.TestCase):
    def test_four_independent_can_ports(self):
        share = Path(get_package_share_directory("piper_nero_teleop"))
        launch = runpy.run_path(str(share / "launch/teleop_dual.launch.py"))
        ports = dict(leader_left_can_port="can7", leader_right_can_port="on",
                     follower_left_can_port="can4", follower_right_can_port="can9")
        for role, namespace in (("leader", "master"), ("follower", "slave")):
            context = LaunchContext()
            context.launch_configurations.update(role=role, **ports)
            for action in launch["generate_launch_description"]().entities:
                if isinstance(action, DeclareLaunchArgument):
                    action.execute(context)
            with patch.object(teleop_launch_common, "Node", side_effect=lambda **params: params):
                nodes = launch["_build_launch"](context)
            controllers = [node for node in nodes if node["executable"] == "nero_ctrl_node"]
            actual = [(node["namespace"], node["parameters"][0]["can_port"]) for node in controllers]
            expected = [(f"{namespace}_{side}", ports[f"{role}_{side}_can_port"])
                        for side in ("left", "right")]
            self.assertEqual(actual, expected)
