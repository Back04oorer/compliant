"""Play a contiguous rollout segment at original speed, without pose interpolation."""

import argparse
import json
import subprocess

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_wrist.bounds import area
from scripts.produce_wrist.movie import (
    BG,
    DIM,
    FRUIT,
    GREEN,
    STAGE,
    ProbeSession,
    RefeedBench,
    calibration,
    dot,
    font,
)

from .policy import CENTER, HALF, OUT


def render(model, first, last):
    src = OUT / f"{model}_free_noisy"
    rows = json.loads(src.with_suffix(".json").read_text())
    assert 1 <= first <= last <= len(rows)
    assert len({r["scene"] for r in rows[first - 1 : last]}) == 1
    with np.load(src.with_suffix(".npz")) as data:
        frames = dict(data)
    ids = frames["idx"]
    ticks = np.flatnonzero((ids >= first) & (ids <= last))
    np.testing.assert_allclose(np.diff(frames["stamps"][ticks]), 0.01, atol=1e-7)
    scene = RefeedBench(ProbeSession().actor.limits)
    scene.setup({})
    t = scene.table
    t.m.vis.global_.offwidth = 1440
    t.m.vis.global_.offheight = 540
    t.m.vis.quality.offsamples = 2
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.38, -0.325, 0.165]
    cam.azimuth, cam.distance, cam.elevation = 173, 1.245, -20
    _, K, T, _ = calibration()
    corners = area(K, T, CENTER, HALF)
    tray = [j for j, n in enumerate(t.names) if n.startswith("tray_")]
    alpha = t.m.geom_rgba[tray, 3].copy()
    big, small = font(25, True), font(20)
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
        "1444x618",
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
        str(OUT / "r12.mp4"),
    ]
    with (
        mj.Renderer(t.m, height=480, width=800) as w,
        mj.Renderer(t.m, height=480, width=640) as top,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for i in ticks[::4]:
            num = ids[i]
            row = rows[num - 1]
            phase = frames["phases"][i]
            t.d.qpos[:] = frames["poses"][i]
            mj.mj_forward(t.m, t.d)
            t.m.geom_rgba[tray, 3] = 0.0
            w.update_scene(t.d, cam)
            t.m.geom_rgba[tray, 3] = alpha
            if phase in ("swing", "follow"):
                off = t.m.joint(row["fruit"] + "_free").qposadr[0]
                for j in range(max(i - 36, 0), i, 3):
                    pos = frames["poses"][j, off : off + 3]
                    if ids[j] == num and pos[2] > 0.055:
                        dot(w.scene, pos, 0.0014 + 0.00010 * (36 + j - i))
            top.update_scene(t.d, "grasp_top")
            view = top.render()
            cv2.polylines(view, [corners], True, (47, 240, 199), 2, cv2.LINE_AA)
            frame = Image.new("RGB", (1444, 618), BG)
            frame.paste(Image.fromarray(w.render()), (0, 62))
            frame.paste(Image.fromarray(view), (804, 62))
            pen = ImageDraw.Draw(frame)

            def label(x, y, txt, color="white", style=big, anchor="lm", pen=pen):
                pen.text((x, y), txt, font=style, fill=color, anchor=anchor)

            label(22, 30, "r12     /     连续抓抛     ·     PPO  100 Hz")
            label(775, 30, "MuJoCo     1×", DIM, small, "rm")
            label(826, 30, "FoundationPose")
            label(1420, 30, "合成 RGB-D     /     随机补料", DIM, small, "rm")
            clock = frames["stamps"][i] - frames["stamps"][ticks[0]]
            fruit = FRUIT[row["fruit"]] if phase != "wait" else "等待补料"
            status = STAGE[phase]
            if phase == "follow":
                status = (
                    f"飞行 {100 * row['distance']:.0f} cm"
                    if row.get("success")
                    else "未完成"
                )
            label(
                22, 578, f"{num - first + 1:02d} / {last - first + 1:02d}      {fruit}"
            )
            label(388, 578, f"{clock:05.2f} s", DIM, small)
            label(775, 578, status, GREEN, big, "rm")
            label(826, 578, frames["ids"][i] or "等待新观测", DIM, small)
            label(
                1420,
                578,
                f"J7   {np.degrees(t.d.qpos[t.pos[6]]):+.1f}°",
                "white",
                big,
                "rm",
            )
            pen.rectangle(
                [0, 613, int(1444 * (i - ticks[0] + 1) / len(ticks)), 617], fill=GREEN
            )
            enc.stdin.write(frame.tobytes())
    if enc.returncode:
        raise RuntimeError("encode failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("first", type=int)
    cli.add_argument("last", type=int)
    render(**vars(cli.parse_args()))
