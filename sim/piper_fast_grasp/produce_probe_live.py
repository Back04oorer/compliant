"""Legion r10. The offline bridge and operator window share the same session."""

import os
import sys

import numpy as np

from .produce_probe import CARRY, VIEW
from .produce_probe_session import ProbeSession
from .produce_probe_window import banner, window
from .produce_recovery_live import zone


def new_session():
    loop = ProbeSession()
    if loop.weights["w1"].shape != (30, 64) or loop.weights["drive_w1"].shape != (
        9,
        32,
    ):
        raise ValueError("r10 试提策略或力度网络不匹配")
    if not all(np.isfinite(v).all() for v in loop.weights.values()):
        raise ValueError("r10 权重异常")
    # Exercise the Chinese overlay before opening any device.
    banner("r10 闭爪试提", "等待新观测")
    return loop


def verify_trials(traces):
    """Fail the offline preflight if a legacy actor or window is wired in."""
    for rows in traces:
        first = next(i for i, row in enumerate(rows) if row["phase"] == "probe")
        carry = next(i for i, row in enumerate(rows) if row["decision_stage"] == CARRY)
        if not (
            carry > first
            and rows[carry]["tip_z"] > rows[first]["tip_z"] + 0.01
            and all(row["jaw_request"] == 0.018 for row in rows[first:carry])
            and all(
                row["decision_stage"] == CARRY
                for row in rows
                if row["phase"] == "reopen"
            )
            and all(
                row["decision_stage"] == VIEW
                for row in rows
                if row["decision"] == "pick"
            )
        ):
            raise RuntimeError("r10 仿真未通过闭爪试提与重抓检查")
    print(
        "r10 闭爪试提离线自检通过",
        len(traces),
        "组",
        sum(map(len, traces)),
        "条指令",
        flush=True,
    )


def main():
    if (
        sys.argv[1:] != ["--after-homing", "--topcam", "centered", "--wait-run"]
        or not os.environ.get("BRIAN_STUDENT_MUX_ID")
        or os.environ.get("BRIAN_STUDENT_TOPCAM") != "centered"
    ):
        raise ValueError("请从 TUI 新版真机实验入口启动")
    from .produce_once_live import (
        BatchTracker,
        CameraView,
        LiveFeedback,
        PreviewModels,
        calibration,
        command_pipe,
        frames,
        quiet_preload,
        resolve_can,
    )

    with quiet_preload():
        loop = new_session()
        serial, K, base, maps = calibration()
        models = PreviewModels(K, base)
        view = CameraView(models, BatchTracker(models))
        view.zone = zone(K, base)
    if sys.stdin.buffer.readline() != b"RUN\n":
        return
    interface = resolve_can(os.environ["NERO_RIGHT_FOLLOWER_CAN"].split(":", 1)[1])
    print(
        "真机 r10，清场且 READY 后按 G 连续抓抛。闭爪试提，PPO 自主重抓，同 ID 需重新观测，30×30 cm 抓取中心，边缘可能拒绝。运行中禁止伸手。P 本件后暂停，S 请求保持并退出，不能替代急停。空区停稳后需重新确认 G。",
        flush=True,
    )
    with (
        frames(serial, maps) as stream,
        LiveFeedback(interface, js_percent=100) as feedback,
        command_pipe() as rpc,
    ):
        window(stream, view, loop, feedback.read, rpc)


if __name__ == "__main__":
    main()
