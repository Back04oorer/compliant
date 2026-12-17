"""No CAN or drivers. Calibration handshake, stability and reset checks."""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from next_nero.impedance_link import FollowerGains, CAL_SAMPLE, CAL_REQUEST, PERIOD_NS, SOFT
from next_nero.release_calibration import CalibratedObserver


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.net = Mock()
        self.net.update.return_value=.01
        self.obs = CalibratedObserver(self.net)
        self.link = FollowerGains(calibrated=True)
        self.values = np.zeros((4,7))
        self.values[0,1]=.04
        self.values[3,2]=1.
        self.t=0
        self.peer=Mock()

    def feed(self, count=1, request=0):
        for _ in range(count):
            self.t+=PERIOD_NS
            p=self.obs.update(self.t,self.values,request)
            frame=CAL_SAMPLE.pack(self.t,*self.values[0],*self.values[2],*np.zeros(7),p,self.obs.token)
            self.link._sample(frame,self.values[2],self.t)
            request=0

    def confirm(self):
        self.assertTrue(self.link.calibrate(self.peer,self.t))
        self.peer.send.assert_called_with(CAL_REQUEST.pack(self.t))
        self.feed(request=self.t)

    def test_lock_and_never_track_a_push(self):
        self.feed(100)
        self.assertFalse(self.link.confirmed)
        self.assertEqual(self.link.recovery.tick,0)
        self.confirm()
        self.assertTrue(self.link.confirmed)
        self.values[0,1]=.12
        self.values[3,2]=3.
        self.feed(200)
        self.assertFalse(self.link.calibrate(self.peer,self.t))
        self.assertAlmostEqual(self.net.neutral[1],.04)
        self.assertAlmostEqual(self.net.reference[2],1.)
        self.assertEqual(self.link.recovery.k,SOFT)

    def test_motion_and_torque_reject(self):
        for channel in (0,3):
            self.setUp()
            self.feed(90)
            self.values[channel,0]+=1.
            self.confirm()
            self.assertFalse(self.link.confirmed)
            self.feed(80)
            self.assertFalse(self.link.confirmed)
            self.assertEqual(self.link.recovery.k,SOFT)

    def test_gap_movement_or_control_reset(self):
        for mode in ('gap','target','disabled'):
            self.setUp()
            self.feed(90)
            self.confirm()
            if mode=='gap':
                self.t+=PERIOD_NS
            elif mode=='target':
                self.values[2,0]=.004
            else:
                self.link.reset('主臂离线')
            self.feed(90)
            self.assertFalse(self.link.confirmed)
            self.assertEqual(self.link.recovery.tick,0)
            self.assertEqual(self.link.free,0)

    def test_reject_stale_ack(self):
        self.feed(80)
        self.assertFalse(self.link.calibrate(self.peer,self.t+100_000_000))
        self.feed(request=self.t-200_000_000)
        self.assertFalse(self.link.confirmed)
        self.assertLess(self.obs.token,0)
