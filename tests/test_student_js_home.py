from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("case", ["reach", "open_closed", "close_wide", "jaw_stuck", "pause_jaw",
                                  "cancel", "pause", "blocked", "no_js", "no_mit", "mit_drift",
                                  "switch_chatter", "js_lost", "old_sample", "long_cycle", "disable",
                                  "return", "return_stuck", "return_pause", "return_stop_closing"])
def test_m_runs_all_joints_in_js_and_requires_mit_feedback(case, monkeypatch):
    pytest.importorskip("rclpy")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"dual_arm_teleop/scripts"))
    monkeypatch.syspath_prepend(str(root/"scripts"))
    import student_js_home as home
    import student_right_bridge as bridge
    np = home.np
    q = np.deg2rad([-13., -90., 11., 121., 6., 2., 76.])
    start = q.copy()
    goal = q + np.array([-.08, .07, .12, -.02, .04, .023, -.009])
    path = SimpleNamespace(goal=goal, sweep=lambda *args, **kw: 2)
    width = {"open_closed": 0., "close_wide": .1, "jaw_stuck": .054, "pause_jaw": .04,
             "cancel": .04}.get(case, home.TRAINING_WIDTH)
    returning = case.startswith("return")
    if returning:
        width = .040
    jaw_command = width
    cmd = q.copy()
    requested = mode = "mit"
    clock = changed = 0.
    injected = False
    modes, progress = [], []
    monkeypatch.setattr(home, "StartPath", lambda: path)
    monkeypatch.setattr(home.time, "monotonic", lambda: clock)
    monkeypatch.setattr(home.sys.stdin, "isatty", lambda: not returning)
    monkeypatch.setattr("builtins.input", lambda _: "" if case == "cancel" else "M")
    monkeypatch.setattr(home, "stop_key", lambda: nullcontext(lambda: case in ("pause", "pause_jaw") and len(progress) > 4))

    def read():
        nonlocal clock, mode, injected, width
        clock += .32 if case == "long_cycle" and len(progress) == 3 else .04
        if clock-changed >= .07 and not (case == "no_js" and requested == "js"
                                        or case == "no_mit" and requested == "mit"):
            mode = requested
        if requested == "js" and case == "switch_chatter" and .105 < clock-changed < .14:
            mode = "mit"
        if requested == "js" and case == "js_lost" and len(progress) == 3:
            mode = "mit"
        if requested == "js" and case == "disable" and len(progress) == 1 and not injected:
            injected = True
            mode = "disabled"  # Only one disabled snapshot, with no new command before cleanup.
        delta = np.clip(cmd-q, -.006, .006)
        if case == "blocked":
            delta[2] = 0
        q[:] += delta
        if case not in ("jaw_stuck", "return_stuck"):
            width += np.clip(jaw_command-width, -.001, .001)
        if case == "mit_drift" and modes[-1:] == ["mit"] and mode == "mit":
            q[5] = goal[5]+.03
        age = .17 if case == "old_sample" and len(progress) == 3 and not injected else 0
        if age:
            injected = True
        return SimpleNamespace(q=q.copy(), qd=delta/.04, width=width, stamp=clock-age,
                               ready=mode == "mit", js_ready=mode == "js")

    def connect():
        assert case != "cancel"
        def send(target, stamp, state, *, mode):
            nonlocal requested, changed, jaw_command
            bridge.validate(target, stamp, state, change_mode=True)
            if mode != requested:
                requested, changed = mode, clock
            modes.append(mode)
            cmd[:] = target[:7]
            jaw_command = target[7]
            if mode == "js":
                if case == "switch_chatter" and progress:
                    assert clock-changed >= .20
                fraction = (cmd-start)/(goal-start)
                assert max(fraction)-min(fraction) < 1e-10
                if returning and 0 < fraction[0] < 1-1e-10:
                    assert jaw_command == home.MAX_WIDTH
                    assert state.width >= home.MAX_WIDTH-.002
                elif returning and fraction[0] > 0 and jaw_command < home.MAX_WIDTH:
                    assert np.allclose(q, goal)
                elif not returning and fraction[0] > 0:
                    assert abs(state.width-home.TRAINING_WIDTH) <= .002
                progress.append(fraction[0])
            elif case in ("jaw_stuck", "pause_jaw", "return_stuck", "return_pause"):
                assert jaw_command == state.width and all(x == 0 for x in progress)
        return send

    if returning:
        def stopped():
            return ((case == "return_pause" and len(progress) > 4) or
                    (case == "return_stop_closing" and progress and progress[-1] > .99 and width < .095))
        if case == "return_stuck":
            with pytest.raises(ValueError, match="目标 100 mm"):
                home.prepare_start(read, connect, execute=True, return_stop=stopped)
        else:
            assert home.prepare_start(read, connect, execute=True, return_stop=stopped) == (case == "return")
            if case == "return_stop_closing":
                assert .076 < jaw_command < .095
    elif case in ("blocked", "jaw_stuck", "no_js", "no_mit", "mit_drift", "js_lost", "old_sample", "long_cycle", "disable"):
        with pytest.raises(ValueError, match={"blocked":"停滞", "jaw_stuck":"夹爪回位停滞", "no_js":"JS 模式反馈",
                                            "no_mit":"切回 MIT", "mit_drift":"MIT 保持",
                                            "js_lost":"模式或使能发生变化", "old_sample":"反馈年龄",
                                            "long_cycle":"周期间隔", "disable":"未确认.*未就绪"}[case]):
            home.prepare_start(read, connect, execute=True)
    else:
        assert home.prepare_start(read, connect, execute=True) == (case in ("reach", "open_closed", "close_wide", "switch_chatter"))
    if case == "cancel":
        assert not modes
    else:
        assert modes[0] == "js" and modes[-1] == "mit"
    if case in ("reach", "open_closed", "close_wide", "switch_chatter", "return"):
        assert progress[-1] == pytest.approx(1.) and mode == "mit"
        assert max(abs(q-goal)) <= home.ARRIVAL
        assert width == pytest.approx(home.TRAINING_WIDTH)


@pytest.mark.parametrize("answers,expected", [
    (["M"], "cancelled"), (["EMPTY", ""], "cancelled"), (["EMPTY", "M"], "connect"),
])
def test_cube_zone_return_requires_both_confirmations(answers, expected, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"scripts"))
    monkeypatch.syspath_prepend(str(root/"dual_arm_teleop/scripts"))
    pytest.importorskip("pinocchio")
    import student_js_home as home

    # Measured pose after the 16:24 descent. Empty-table sweeps are clear,
    # while one finger already starts inside the reserved placement volume.
    q = home.np.deg2rad([-109.7, -57.2, 115.3, 98.6, 53.8, -8.5, 63.2])
    state = SimpleNamespace(q=q, qd=[0.]*7, width=.03071)
    prompts = []
    responses = iter(answers)
    def answer(prompt):
        prompts.append(prompt)
        return next(responses)
    def connect():
        raise RuntimeError("mock connection reached")

    monkeypatch.setattr(home.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    if expected == "connect":
        with pytest.raises(RuntimeError, match="mock connection reached"):
            home.prepare_start(lambda: state, connect, execute=True, confirmed=True)
    else:
        assert home.prepare_start(lambda: state, connect, execute=True, confirmed=True) is False
    assert "EMPTY" in prompts[0]
    if len(answers) > 1:
        assert "输入 M" in prompts[1]
    with pytest.raises(home.CubeZoneClearanceError):
        home.prepare_start(lambda: state, connect, execute=False)


def test_topcam_full_open_return_path(monkeypatch):
    pytest.importorskip("pinocchio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import student_js_home as home
    from student_start_pose import TOPCAM_SCENE
    path = home.StartPath(scene_path=TOPCAM_SCENE)
    # MuJoCo lifted endpoint and the low feedback sample from 21:36.
    lifted = SimpleNamespace(q=[.068437, .469499, -.025005, 1.101574, -.003216, -.590414, 1.545408],
                             width=.0388)
    assert home.check_return_path(path, lifted, home.legal_seed(lifted.q), home.MAX_WIDTH) > 1
    low = SimpleNamespace(q=[.090129, .726022, -.048293, 1.432252, .059306, .023510, .968117],
                          qd=[0.]*7, width=.08221)
    with pytest.raises(home.CubeZoneClearanceError):
        home.prepare_start(lambda: low, lambda: pytest.fail("unexpected motion"), execute=True,
                           scene_path=TOPCAM_SCENE, return_stop=lambda: False)


def test_wide_home_clears_reserved_square(monkeypatch):
    pytest.importorskip("pinocchio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from student_start_pose import StartPath, TOPCAM_SCENE
    path = StartPath(scene_path=TOPCAM_SCENE, wide=True)
    assert list(path.shapes[-1].halfSide) == pytest.approx([.18, .18, .03])
    path.sweep(path.goal, path.goal, .076, .100)


def test_centered_home_reserves_shifted_rectangle(monkeypatch):
    pytest.importorskip("pinocchio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from student_start_pose import StartPath, TOPCAM_SCENE
    from student_js_home import home_workspace
    path = StartPath(scene_path=TOPCAM_SCENE, **home_workspace("centered"))
    assert list(path.shapes[-1].halfSide) == pytest.approx([.13, .18, .03])
    assert list(path.fixed[-1].getTranslation())[:2] == pytest.approx([-.410, .018])
    path.sweep(path.goal, path.goal, .076, .100)
