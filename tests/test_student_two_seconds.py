"""Drive the recorded-layout MuJoCo plant with the commands from the TUI control loop."""
import json
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("profile", ["under2s_spatial_03", "open_first_followup"])
def test_timed_tui_lifts_and_holds(monkeypatch, profile, tmp_path):
    pytest.importorskip("live_preview")
    from sim.piper_fast_grasp import student_trial
    from sim.piper_fast_grasp.deadline_env import spatial_observation
    from sim.piper_fast_grasp.student_right import CHECKPOINT, Controller
    from sim.piper_fast_grasp.timed_eval import AuditEnv, timings

    assert CHECKPOINT.parent.name == "open_first_followup"
    current = profile == CHECKPOINT.parent.name
    directory = CHECKPOINT.parent.parent / profile
    ctrl = Controller() if current else Controller(directory / "student.pt")
    plant = AuditEnv()
    plant.episode_steps = 201 if current else 100
    assert ctrl.timed and ctrl.profile == profile
    plant.model.opt.noslip_iterations = 16
    if current:
        layout = json.loads((directory / "latest_layout.json").read_text())["box_xy_yaw"]
    else:
        layout = json.loads((directory / "measured.json").read_text())["layout"]
    obs, _ = plant.reset(seed=123000, options={"box_xy_yaw": layout})
    clock = [100.]
    monkeypatch.setattr(student_trial, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    state = SimpleNamespace(ready=True, js_ready=False)
    area = SimpleNamespace(center=np.r_[plant.layout_center, plant.start_z], half_span=.05)
    commands, holds = [], []

    def rpc(op, **request):
        if op == "start":
            assert request == {"profile": profile}
            state.ready, state.js_ready = False, True
            return [*state.q, state.width]
        if op == "target":
            commands.append(request)
        elif op == "hold":
            holds.append(request)
        else:
            assert op == "observe"

    trial = student_trial.StudentTrial(ctrl, area, rpc)

    def simulate_js(action):
        # The plant consumes only the emitted eight-value JS packet. Convert
        # its position increment to the training actuator's PD velocity lead.
        command = np.asarray(commands[-1]["target"])
        q = plant.data.qpos[plant.qa]
        velocity = (command[:7]-q)/student_trial.PERIOD
        plant.reference.qpos[plant.qa] = q + velocity*(student_trial.PERIOD+plant.velocity_feedforward)
        return command[7]/2

    monkeypatch.setattr(plant, "_action_goal", simulate_js)
    previous_opening = .076
    for step in range(150 if current else 100):
        clock[0] += student_trial.PERIOD
        state.q = plant.data.qpos[plant.qa].copy()
        state.qd = plant.data.qvel[plant.dofs].copy()
        state.width = float(-np.diff(plant.data.qpos[plant.fingers])[0])
        cal = ctrl.cal
        state.effort = cal["onset_effort_N"] + obs[24]/cal["simulated_amplitude"]*(
            cal["loaded_effort_N"] - cal["onset_effort_N"])
        state.stamp = clock[0]
        if step == 0 or step*30//50 != (step-1)*30//50:
            frame_stamp = clock[0]
        if step == 0:
            trial.start("run", state, obs[:7], frame_stamp)
            clock[0] += student_trial.PERIOD if current else .000001
            state.stamp = clock[0]
        trial.tick(state, obs[:7], frame_stamp)
        if trial.mode == "done":
            break
        assert len(commands) == step+1
        action = commands[-1]["action"]
        expected = ctrl.actor.predict(spatial_observation(plant, obs))[0]
        np.testing.assert_allclose(action, expected, rtol=0, atol=2e-5)
        goal = commands[-1]["target"]
        assert max(abs(goal[:7]-state.q)) <= .05500001
        assert abs(goal[7]-previous_opening) <= .00320001
        previous_opening = goal[7]
        obs, *_ = plant.step(action)
    result = timings(plant)
    print(f"TUI {profile}: {len(commands)} JS targets, {result}, mode={trial.mode}")
    assert trial.mode == "done"
    if current:
        assert not result["table_contact"]
        # Follow the accepted MIT target for another second with the nominal
        # follower gains and the plant's simulated gravity compensation.
        last = np.array(commands[-1]["target"])
        kp = np.array([8., 8., 8., 8., 6., 5., 3.])
        kd = np.array([.8, .8, .8, .7, .5, .4, .3])
        plant.kp = kp
        plant.model.actuator_gainprm[plant.arm, 0] = kp
        plant.model.actuator_biasprm[plant.arm, 1] = -kp
        plant.model.actuator_biasprm[plant.arm, 2] = -kd
        def simulate_mit(_):
            plant.reference.qpos[plant.qa] = last[:7]
            return last[7]/2
        monkeypatch.setattr(plant, "_action_goal", simulate_mit)
        for _ in range(50):
            plant.step(np.zeros(5))
        result = timings(plant)
        print(f"After simulated MIT hold: {result}")
        assert not result["table_contact"]
        assert result["stationary_finish_s"] is not None
        after_switch = plant.samples[-1000:]
        heights = [cube[2] - plant.start_z for _, _, cube, _ in after_switch]
        print(f"MIT second: min height {min(heights):.5f}, end height {heights[-1]:.5f}, "
              f"bilateral samples {sum(grip for _, grip, _, _ in after_switch)}/1000, "
              f"last width target {last[7]:.5f}")
        # S preserves the grasp target. The softer MIT arm may settle below
        # the lift height reached by the moving JS servo.
        assert all(grip for _, grip, _, _ in after_switch)
        (tmp_path / "js_targets.json").write_text(json.dumps(commands))
        widths = [cmd["width_in"] for cmd in commands]
        full = next(i for i, w in enumerate(widths) if w >= .099)
        close = next(i for i, cmd in enumerate(commands)
                     if .05*(cmd["action"][4]+1) < widths[i]-.002)
        assert 0 < full < close
    else:
        assert result["passed"]
    assert holds == [{"reason": "Measured lift >=200 mm for 1 s", "keep_target": True}]
