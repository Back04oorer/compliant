"""Offline tests with synthetic telemetry only."""
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from next_nero.impedance import SOFT
from next_nero.release_data import force_history
from next_nero.release_eval import Policy, Stream
from next_nero.release_model import ReleaseNet, features


class ReleaseTests(unittest.TestCase):
    def test_stream_matches_full_causal_sequence(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        net = ReleaseNet().eval()
        q = torch.randn(2,45,7)*.003
        motor = torch.randn_like(q)
        cmd = torch.randn(2,7)*.005
        stream = Stream(net)
        with torch.inference_mode():
            pred = net(features(q,motor,cmd))[0][:,:,0].sigmoid()
            streamed = np.stack([stream.update(x.numpy(),cmd.numpy(),tau.numpy())
                                 for x,tau in zip(q.unbind(1),motor.unbind(1))],1)
        np.testing.assert_allclose(streamed,pred.numpy(),atol=2e-6)

    def test_fixed_baseline_rejects_constant_bias_but_retains_sustained_load(self):
        cmd = torch.zeros(1,7)
        q = torch.zeros(1,100,7)
        motor = torch.ones_like(q)
        q[:,20:,2] = .02
        motor[:,20:,3] += .5
        zero = q[:,:1].clone(), motor[:,:1].clone()
        x = features(q,motor,cmd,zero=zero)
        shifted = features(q+.05,motor+1.4,cmd,zero=(zero[0]+.05,zero[1]+1.4))
        torch.testing.assert_close(x,shifted,atol=1e-5,rtol=1e-5)
        self.assertGreater(x[0,-1,9].item(),1.)
        self.assertGreater(x[0,-1,52].item(),1.)

    def test_no_future_leakage(self):
        q, motor = torch.randn(2,4,100,7)
        cmd = torch.randn(4,7)
        a = features(q,motor,cmd)
        q[:,47:] += 8
        motor[:,47:] -= 20
        torch.testing.assert_close(a[:,:47],features(q,motor,cmd)[:,:47])

    def test_held_contact_delays_entry_and_cannot_command_gains(self):
        class Stub:
            k = SOFT
            start = tick = quiet_until = 1
            def update(self, *_):
                self.tick += 1
                return SOFT if self.tick<=self.quiet_until else SOFT+.001
        policy = Policy(1,Stub,quiet=3)
        policy.stream = Mock()
        policy.stream.update.side_effect = [np.array([p]) for p in [.99,.1,.1,.9,.1,.1,.1]]
        x = np.zeros((1,7))
        k = [policy(x,x,x,x)[0] for _ in range(7)]
        self.assertEqual(k,[SOFT]*6+[SOFT+.001])

    def test_force_profiles(self):
        rng = np.random.default_rng(10)
        for j in range(12):
            f = force_history(rng,j)
            self.assertTrue(np.isfinite(f).all())
            self.assertFalse(f[:50].any())
            if j==0:
                self.assertFalse(f.any())
            if j==6:
                self.assertGreater(np.linalg.norm(f[-1]),0)
