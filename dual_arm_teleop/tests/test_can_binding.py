import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from can_by_serial import resolve_can


class BindingTest(unittest.TestCase):
    def test_binding_follows_serial_and_requires_unique_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = root / "net"
            net.mkdir()
            for name, serial in [("can0", "right"), ("can1", "other")]:
                adapter = root / name
                adapter.mkdir()
                for attr, value in [("serial", serial), ("idVendor", "1d50"), ("idProduct", "606f")]:
                    (adapter / attr).write_text(value)
                interface = net / name
                interface.mkdir()
                (interface / "type").write_text("280")
                (interface / "device").symlink_to(adapter)
            self.assertEqual(resolve_can("right", net), "can0")
            (net / "can0").rename(net / "can3")
            (net / "can1").rename(net / "can0")
            self.assertEqual(resolve_can("right", net), "can3")
            with self.assertRaises(ValueError):
                resolve_can("absent", net)
            (root / "can1" / "serial").write_text("right")
            with self.assertRaises(ValueError):
                resolve_can("right", net)
