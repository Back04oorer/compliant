"""Replay a held-out physics episode at simulation time, with PPO choices and a close-up."""

import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import BG, DIM, font

from . import episodes as env
from .episodes import p
from .final import final_init


def record(seed=8063404):
    final_init()
    log = []

    def capture(t, phase, row, a):
        last = a.policy.trace[-1][2] if a.policy.trace else None
        if phase == "observe":
            label = "等待新观测"
        elif phase == "hold":
            label = "随挥完成"
        elif phase == "swing":
            label = "抛出" if row["release"] else "起摆"
        elif phase == "reopen":
            label = "张爪"
        elif phase == "close":
            label = "合爪"
        elif last == p.LIFT:
            label = "抬离"
        elif phase == "descend":
            label = "下降"
        else:
            label = "接近"
        log.append((t.d.time, t.d.qpos.copy(), label, len(a.fresh) + 1, a.aperture))

    policy = p.Policy(p.load())
    r, _ = env.run(seed, "double", policy, show=capture)
    assert r["good"] and len(r["fresh"]) == 2
    print(seed, r["commands"], r["fresh"], r["distance"], flush=True)
    return next(iter(env.b.models.values())), log


def main():
    t, rows = record()
    W, H = 1320, 474
    t.m.vis.global_.offwidth = W
    t.m.vis.global_.offheight = H
    c1, c2 = mj.MjvCamera(), mj.MjvCamera()
    c1.lookat[:] = [-0.365, -0.36, 0.197]
    c1.azimuth, c1.distance, c1.elevation = 171, 1.28, -16
    c2.lookat[:] = [-0.412, -0.034, 0.073]
    c2.azimuth, c2.distance, c2.elevation = 6, 0.44, -32
    big, small = font(24, True), font(21)
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H + 116}",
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
        "16",
        "-movflags",
        "+faststart",
        str(p.OUT / "double.mp4"),
    ]
    with (
        mj.Renderer(t.m, height=H, width=840) as wide,
        mj.Renderer(t.m, height=H, width=476) as detail,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        stamps = np.array([r[0] for r in rows])
        for time in np.arange(stamps[0], stamps[-1] + 0.60, 0.04):
            _, q, phase, n, gap = rows[
                max(0, np.searchsorted(stamps, time, side="right") - 1)
            ]
            t.d.qpos[:] = q
            mj.mj_forward(t.m, t.d)
            frame = Image.new("RGB", (W, H + 116), BG)
            for x, r, cam in [(0, wide, c1), (844, detail, c2)]:
                r.update_scene(t.d, cam)
                frame.paste(Image.fromarray(r.render()), (x, 58))
            draw = ImageDraw.Draw(frame)
            color = "#89F1D9"
            draw.text(
                (22, 28), "r9    /    PPO 自主重抓", font=big, anchor="lm", fill="white"
            )
            draw.text(
                (818, 28), "MuJoCo 物理仿真      1×", font=small, anchor="rm", fill=DIM
            )
            draw.text((865, 28), "夹爪近景", font=big, anchor="lm", fill="white")
            draw.text(
                (W - 22, 28), f"{gap * 1000:.1f} mm", font=small, anchor="rm", fill=DIM
            )
            draw.text(
                (22, H + 86),
                f"第 {n} 次抓取     /     {phase}",
                font=big,
                anchor="lm",
                fill=color,
            )
            draw.text(
                (818, H + 86),
                "初始抓点和第一次更新均有偏差",
                font=small,
                anchor="rm",
                fill=DIM,
            )
            draw.text(
                (865, H + 86),
                f"已重定位 {n - 1} 次",
                font=small,
                anchor="lm",
                fill=color,
            )
            draw.text(
                (W - 22, H + 86),
                f"{min(time, stamps[-1]) - stamps[0]:.2f} s",
                font=small,
                anchor="rm",
                fill=DIM,
            )
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
