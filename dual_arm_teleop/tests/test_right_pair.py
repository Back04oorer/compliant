"""Exercise right-only sequencing, feedback timeout and cleanup without CAN I/O."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import right_pair as pair


class RightPairTest(unittest.TestCase):
    def exercise(self, follower_replies):
        node = MagicMock()
        callbacks, events, active = {}, [], []
        now = 100
        node.count_publishers.return_value = 0
        def subscribe(_, topic, callback, qos):
            callbacks[topic] = callback
        node.create_subscription.side_effect = subscribe
        @contextmanager
        def driver(role):
            active.append(role)
            events.append(("start", role))
            try:
                yield MagicMock(poll=lambda: None)
            finally:
                active.remove(role)
                events.append(("stop", role))

        both_seen = False
        def spin(*args, **kwargs):
            nonlocal now, both_seen
            now += 1
            sample = pair.JointState(position=[0.0] * 8)
            if "follower" in active and follower_replies:
                callbacks[pair.FOLLOWER](sample)
            if "leader" in active:
                if both_seen:
                    raise KeyboardInterrupt
                callbacks[pair.MASTER](sample)
                callbacks[pair.COMMAND](sample)
                callbacks[pair.SELECTED](pair.String(data=pair.MASTER))
                both_seen = True

        env = dict(NERO_TELEOP_SCOPE="right", NERO_RIGHT_LEADER_CAN="leader",
                   NERO_RIGHT_FOLLOWER_CAN="follower")
        with patch.dict(os.environ, env), patch.object(pair, "local_controllers", return_value=set()), \
             patch.object(pair, "prepare") as prepare, patch.object(pair, "driver", driver), \
             patch.object(pair.rclpy, "spin_once", spin), patch.object(pair.time, "monotonic", lambda: now):
            if follower_replies:
                with self.assertRaises(KeyboardInterrupt):
                    pair.run(node)
            else:
                with self.assertRaisesRegex(RuntimeError, "超时"):
                    pair.run(node)
            prepare.assert_called_once_with("pair")
        return events

    def test_pair_order_and_shutdown(self):
        self.assertEqual(self.exercise(True), [("start", "follower"), ("start", "leader"),
                                               ("stop", "leader"), ("stop", "follower")])

    def test_missing_follower_stops_before_leader(self):
        self.assertEqual(self.exercise(False), [("start", "follower"), ("stop", "follower")])
