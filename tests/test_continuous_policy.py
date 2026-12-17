import torch

from sim.piper_fast_grasp.continuous_policy import Continuous, INPUTS, OUTPUTS, encode


def test_actor_has_no_onset_or_timeout():
    x = torch.zeros(2,12)
    raw = torch.zeros(2,5)
    weights = torch.zeros(OUTPUTS, INPUTS)
    weights[0,0] = 1.
    policy = Continuous(raw)
    assert torch.equal(policy.action(weights,x,raw), raw)
    for i in range(350):
        # Both below the old .65 threshold, even for a closed jaw near the table.
        policy.push(torch.tensor([[.1,0.,0.],[-.1,0.,0.]]), torch.full((2,1), .15))
        delta = policy.action(weights,x,raw)
        assert delta[0,0] > 0 and delta[1,0] < 0
        assert torch.equal(delta[:,1:], raw[:,1:])
    # Reversing learned weights must reverse the response without changing the input.
    assert torch.allclose(policy.action(-weights,x,raw), -delta)
    for i in range(12):
        policy.push(torch.zeros(2,3), torch.ones(2,1))
    assert torch.equal(policy.action(weights,x,raw),raw)


def test_estimation_uses_only_past_commands_and_accepts_irregular_samples():
    torch.manual_seed(318)
    net = torch.nn.Linear(220,4)
    rows = torch.randn(3,7,37)*.01
    rows[:,:,21] = torch.tensor([0.,.01,.02,.02,.050599,.061,.072])
    rows[:,:,22] = rows[:,:,21]+.004
    force, prob = encode(net, rows)
    assert torch.isfinite(force).all() and (prob>0).all()
    rows[:,-1,14:21] += 1.
    rows[:,-1,22] += 1.
    f2,p2 = encode(net,rows)
    assert torch.equal(force, f2) and torch.equal(prob, p2)


def test_batch_and_single_controller_agree():
    torch.manual_seed(7202)
    x = torch.randn(3,12)
    prior = torch.randn(3,5)*.1
    weights = torch.randn(OUTPUTS,INPUTS)
    batch = Continuous(x)
    for _ in range(18):
        batch.push(torch.randn(3,3), torch.rand(3,1))
    expected = batch.action(weights.expand(3,-1,-1),x,prior)
    for i in range(3):
        c = Continuous(x[i:i+1])
        c.history.copy_(batch.history[i:i+1])
        assert torch.allclose(c.action(weights,x[i:i+1],prior[i:i+1]), expected[i:i+1],atol=1e-6)
