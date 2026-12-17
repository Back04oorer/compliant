"""Packet-only GRU gating checks. Never open a device."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from next_nero.impedance_link import FollowerGains, PERIOD_NS, GRU_SAMPLE, SOFT, SAMPLE


class GateTest(unittest.TestCase):
    def setUp(self):
        self.link = FollowerGains(gru=True)
        self.axis = np.eye(7)[0]
        self.now = 0

    def send(self, n, err, torque, score, cmd=0.):
        out = []
        for _ in range(n):
            self.now += PERIOD_NS
            x = self.axis*cmd
            packet = GRU_SAMPLE.pack(self.now, *(x+err*self.axis), *x, *(self.axis*torque), score)
            packets = [packet]
            class Peer:
                def recv(self, size):
                    if packets:
                        return packets.pop()
                    raise BlockingIOError
            self.link.tick(Peer(), x, self.now, self.now, True)
            out.append(self.link.recovery.k)
        return np.array(out)

    def wait_return(self):
        self.send(80,0,0,.05)
        self.send(50,.03,.25,.97)
        self.assertTrue((self.send(80,.02,.1,.8)==SOFT).all())
        self.assertTrue(self.link.pending)

    def test_consecutive_clear_and_active_protection(self):
        self.wait_return()
        self.assertEqual(self.send(11,.02,.1,.1).max(),SOFT)
        self.send(1,.02,.1,.20)
        self.assertEqual(self.send(11,.02,.1,.1).max(),SOFT)
        self.assertGreater(self.send(1,.02,.1,.1)[0],SOFT)
        self.assertEqual(self.send(60,.02,.1,.1).max(),1.)
        self.assertLess(self.send(1,.021,.1,.99)[0],1.)
        self.assertIn('再次外偏',self.link.diagnostics(self.now))

    def test_timeout_and_no_autonomous_rise(self):
        self.wait_return()
        self.assertEqual(self.send(230,.02,.1,.99).max(),SOFT)
        self.assertIn('GRU 等待超时',self.link.diagnostics(self.now))
        self.assertTrue((self.send(120,.02,.1,.01)==SOFT).all())

    def test_target_gap_invalid_score(self):
        for why in ['target','gap','nan','range']:
            self.setUp()
            self.wait_return()
            if why=='gap':
                self.now += PERIOD_NS
            self.send(1,.02,.1,dict(nan=np.nan,range=1.1).get(why,.1),.004 if why=='target' else 0.)
            self.assertFalse(self.link.pending)
            self.assertEqual(self.link.free,0)
            self.assertEqual(self.link.recovery.k,SOFT)

    def test_wrong_protocol_fails_soft(self):
        from unittest.mock import Mock
        self.wait_return()
        peer=Mock()
        peer.recv.return_value=SAMPLE.pack(self.now,*np.zeros(21))
        self.link.ratio=.8
        self.link.tick(peer,self.axis*0,self.now,self.now,True)
        self.assertAlmostEqual(self.link.ratio,.78)
        self.assertFalse(self.link.pending)
