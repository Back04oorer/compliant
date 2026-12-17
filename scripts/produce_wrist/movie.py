"""Replay original 100 Hz r11 poses at 25 fps. No interpolation, IK or retiming."""

import argparse
import json
import subprocess

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_probe.refill_movie import (
    ACTION,
    BG,
    DIM,
    GREEN,
    ORANGE,
    ProbeSession,
    RefeedBench,
    calibration,
    dot,
    font,
    outline,
    zone,
)

from .policy import OUT

STAGE = {
    **ACTION,
    "observe": "重新观察",
    "reopen": "松爪重试",
    "approach": "调整腕姿",
    "transfer": "转向新目标",
    "settle": "停稳复查",
    "sense": "等候 3D 锁定",
    "wait": "等待投料",
}
FRUIT = {"banana": "香蕉", "lemon": "柠檬", "carrot": "胡萝卜"}


def render(source, lo, hi, dest, label):
    file = OUT / f"{source}_free_noisy"
    rows = json.loads(file.with_suffix(".json").read_text())
    with np.load(file.with_suffix(".npz")) as data:
        data = dict(data)
    idx = data["idx"]
    selected = np.flatnonzero((idx >= lo) & (idx <= hi))
    assert len({r["scene"] for r in rows[lo - 1 : hi]}) == 1
    np.testing.assert_allclose(np.diff(data["stamps"][selected]), 0.01, atol=1.0e-7)
    b = RefeedBench(ProbeSession().actor.limits)
    b.setup({})
    t = b.table
    t.m.vis.global_.offwidth = 1440
    t.m.vis.global_.offheight = 540
    t.m.vis.quality.offsamples = 2
    wide = mj.MjvCamera()
    wide.lookat[:] = [-0.38, -0.325, 0.165]
    wide.azimuth, wide.distance, wide.elevation = 173, 1.245, -20
    _, K, T, _ = calibration()
    corners = zone(K, T)
    tray = [i for i, n in enumerate(t.names) if n.startswith("tray_")]
    alpha = t.m.geom_rgba[tray, 3].copy()
    large, small = font(25, True), font(20)
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1444x646",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(OUT / (dest + ".mp4")),
    ]
    with (
        mj.Renderer(t.m, height=480, width=800) as w,
        mj.Renderer(t.m, height=480, width=640) as top,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for i in selected[::4]:
            n = idx[i]
            row = rows[n - 1]
            phase = data["phases"][i]
            t.d.qpos[:] = data["poses"][i]
            mj.mj_forward(t.m, t.d)
            t.m.geom_rgba[tray, 3] = 0.0
            w.update_scene(t.d, wide)
            t.m.geom_rgba[tray, 3] = alpha
            outline(w.scene)
            if phase in ("sense", "swing", "follow"):
                a = t.m.joint(row["fruit"] + "_free").qposadr[0]
                for j in range(max(i - 32, 0), i, 3):
                    if idx[j] == n and data["phases"][j] != "wait":
                        pos = data["poses"][j, a : a + 3]
                        if pos[2] > 0.055:
                            dot(w.scene, pos, 0.0015 + 0.00011 * (32 + j - i))
            top.update_scene(t.d, "grasp_top")
            view = top.render()
            cv2.polylines(view, [corners], True, (47, 240, 199), 2, cv2.LINE_AA)
            frame = Image.new("RGB", (1444, 646), BG)
            frame.paste(Image.fromarray(w.render()), (0, 62))
            frame.paste(Image.fromarray(view), (804, 62))
            draw = ImageDraw.Draw(frame)
            clock = data["stamps"][i] - data["stamps"][selected[0]]
            axis = t.d.site_xmat[t.tip].reshape(3, 3)[:, 0]
            az = float(np.degrees(np.arctan2(-axis[1], -axis[0])))
            stage = STAGE[phase]
            title = "等待新来料" if phase == "wait" else FRUIT[row["fruit"]]
            msg = "抛后保持原姿态" if row["hold_after_throw"] else "起始姿态"
            detail = "空区"
            shade = GREEN
            if phase == "sense":
                msg = "已投入，等待稳定观测"
                detail = data["ids"][i] or "识别中"
            elif phase != "wait":
                msg = f"首次触桌后 {row['after_landing_s']:.2f} 秒启动"
                detail = f"{row['uid']}    /    首次锁定时 PPO 选择 {row['action_deg']:+.0f}°"
                prior = data["phases"][max(0, i - 880) : i]
                hist = prior[idx[max(0, i - 880) : i] == n]
                tries = np.count_nonzero(
                    (hist[1:] == "reopen") & (hist[:-1] != "reopen")
                )
                if tries:
                    msg = f"PPO 重抓   /   第 {tries + 1} 次尝试"
                    if phase == "transfer":
                        stage = "重新接近"
                if phase == "follow":
                    if row.get("success"):
                        msg = f"抛出   /   −Y 飞行 {100 * row['distance']:.0f} cm"
                    else:
                        shade = ORANGE
                        msg = (
                            "未确认松爪，仿真暂停"
                            if row["status"] == "release"
                            else "本次未成功"
                        )
                        stage = "本次失败"

            def text(x, y, s, f=small, color=DIM, side="lm", draw=draw):
                draw.text((x, y), s, font=f, fill=color, anchor=side)

            text(22, 30, "r11    /    " + label, large, "white")
            text(775, 30, "MuJoCo    1×", small, DIM, "rm")
            text(826, 30, "FoundationPose", large, "white")
            text(1422, 30, "合成 RGB-D    /    30 × 30 cm", small, DIM, "rm")
            text(
                22,
                573,
                f"{n - lo + 1:02d} / {hi - lo + 1:02d}      {title}",
                large,
                "white",
            )
            text(775, 573, stage, large, shade, "rm")
            text(22, 613, f"连续回放    {clock:05.2f} s")
            text(775, 613, msg, small, shade, "rm")
            text(826, 573, "夹爪当前偏航", small, DIM)
            text(1422, 573, f"{az:+.0f}°", large, "white", "rm")
            text(826, 613, detail, small, shade)
            draw.rectangle(
                [0, 641, int(1444 * (i - selected[0] + 1) / len(selected)), 645],
                fill=GREEN,
            )
            enc.stdin.write(frame.tobytes())
    if enc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("lo", type=int)
    parser.add_argument("hi", type=int)
    parser.add_argument("dest")
    parser.add_argument("label")
    args = parser.parse_args()
    render(**vars(args))
