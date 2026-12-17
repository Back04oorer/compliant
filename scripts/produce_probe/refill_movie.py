"""Render continuous recorded segments without advancing or resampling the policy."""

import argparse
import json
import subprocess

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import BG, DIM, font
from scripts.produce_side.movie import dot
from sim.piper_fast_grasp.produce_recovery_live import zone

from .refill import CENTER, HALF, OUT, ProbeSession, RefeedBench, calibration

GREEN = "#61E7C6"
ORANGE = "#FFBD76"
SECTIONS = {
    "refill": [
        ("feed_center", 6, 10, "01    向中间投入   /   大致顺着夹爪"),
        ("feed_free", 22, 24, "02    全区随手丢   /   朝向随机"),
        ("feed_soft", 14, 15, "03    轻投到中间   /   多出一个识别结果"),
    ],
    "streak": [("feed_soft", 16, 30, "轻投到中间   /   连续 15 件")],
    "repeat": [("verify_center", 33, 59, "复测   /   向中间投入   /   连续 27 件")],
}
ACTION = {
    "wait": "保持上次抛完的姿态",
    "sense": "等待视觉锁定",
    "approach": "接近目标",
    "transfer": "直接转向下一件",
    "settle": "停稳",
    "descend": "下降",
    "close": "合爪",
    "probe": "闭爪试提",
    "swing": "起摆抛出",
    "follow": "随挥结束",
}


def outline(scene):
    xy = CENTER + HALF * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    pts = np.column_stack((xy, np.full(4, 0.005)))
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        g = scene.geoms[scene.ngeom]
        shape = mj.mjtGeom.mjGEOM_CAPSULE
        mj.mjv_initGeom(
            g,
            shape,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([0.1, 0.83, 0.68, 1.0], dtype=np.float32),
        )
        mj.mjv_connector(g, shape, 0.0016, a, b)
        g.emission = 0.45
        scene.ngeom += 1


def labels(phase, row, uid, hint, ending):
    if phase == "wait":
        return "空区  ·  等待来料", "未锁定", DIM
    if phase == "sense":
        if ending and row["status"] == "timeout":
            return "2 秒未锁定  ·  仿真移走该件", uid, ORANGE
        if "偏航" in hint or "贴边" in hint:
            return hint.split(" ", 1)[1], uid, ORANGE
        if "lemon-" in hint and "carrot-" in uid and row["fruit"] == "carrot":
            return "只有胡萝卜  ·  误检出柠檬", uid, ORANGE
        if not uid:
            return "等待新画面", "检测中", DIM
        return hint.partition(" ")[2] or "确认新位姿", uid, GREEN
    timing = f"触桌后 {row['after_landing_s']:.2f} 秒启动"
    if phase == "follow" and row["success"]:
        timing = f"本次飞行距离   {100 * row['distance']:.0f} cm  (−Y)"
    return timing, "目标   " + uid, GREEN


def draw_section(t, w, top, wide, corners, enc, spec, fonts):
    key, lo, hi, title = spec
    file = OUT / f"{key}_noisy"
    rows = json.loads(file.with_suffix(".json").read_text())
    assert len({r["scene"] for r in rows[lo - 1 : hi]}) == 1
    if hi - lo > 1 and key != "feed_free":
        assert all(
            r.get("success") and r["first_phase"] == "transfer"
            for r in rows[lo - 1 : hi]
        )
    with np.load(file.with_suffix(".npz")) as archive:
        data = dict(archive)
    idx = data["idx"]
    selected = np.flatnonzero((lo <= idx) & (idx <= hi))
    np.testing.assert_allclose(np.diff(data["stamps"][selected]), 0.01, atol=1e-7)
    large, small = fonts
    # SideBench measures first contact with the flat table. Its tray has no
    # collision geometry. Omit that decoration from the side view only.
    tray = [i for i, name in enumerate(t.names) if name.startswith("tray_")]
    alpha = t.m.geom_rgba[tray, 3].copy()
    for i in selected[::4]:
        n = idx[i]
        row = rows[n - 1]
        phase = data["phases"][i]
        t.d.qpos[:] = data["poses"][i]
        mj.mj_forward(t.m, t.d)
        t.m.geom_rgba[tray, 3] = 0
        w.update_scene(t.d, wide)
        t.m.geom_rgba[tray, 3] = alpha
        outline(w.scene)
        if phase in ("sense", "swing", "follow"):
            a = t.m.joint(row["fruit"] + "_free").qposadr[0]
            for j in range(max(0, i - 32), i, 3):
                if idx[j] != n or data["phases"][j] == "wait":
                    continue
                p = data["poses"][j, a : a + 3]
                if p[2] > 0.055:
                    dot(w.scene, p, 0.0015 + 0.00011 * (32 + j - i))
        top.update_scene(t.d, "grasp_top")
        view = top.render()
        cv2.polylines(view, [corners], True, (47, 240, 199), 2, cv2.LINE_AA)
        frame = Image.new("RGB", (1444, 616), BG)
        frame.paste(Image.fromarray(w.render()), (0, 64))
        frame.paste(Image.fromarray(view), (804, 64))
        draw = ImageDraw.Draw(frame)
        ending = idx[min(i + 45, len(idx) - 1)] != n
        hint, desc, color = labels(phase, row, data["ids"][i], data["hints"][i], ending)
        for x, y, s, f, c, anchor in [
            (22, 30, title, large, "white", "lm"),
            (776, 31, "MuJoCo    r10    /    1×", small, DIM, "rm"),
            (826, 30, "FoundationPose", large, "white", "lm"),
            (1422, 31, "合成 RGB-D    /    30 × 30 cm", small, DIM, "rm"),
            (22, 578, f"{n - lo + 1:02d}  /  {hi - lo + 1:02d}", small, DIM, "lm"),
            (135, 578, ACTION[phase], large, "white", "lm"),
            (776, 578, hint, small, color, "rm"),
            (826, 578, desc, small, color, "lm"),
            (
                1422,
                578,
                f"+{data['stamps'][i] - data['stamps'][selected[0]]:05.2f} s",
                small,
                DIM,
                "rm",
            ),
        ]:
            draw.text((x, y), s, font=f, fill=c, anchor=anchor)
        enc.stdin.write(frame.tobytes())


def main(movie):
    bench = RefeedBench(ProbeSession().actor.limits)
    bench.setup({})
    t = bench.table
    t.m.vis.global_.offwidth = 1440
    t.m.vis.global_.offheight = 540
    t.m.vis.quality.offsamples = 2
    wide = mj.MjvCamera()
    wide.lookat[:] = [-0.38, -0.325, 0.165]
    wide.azimuth, wide.distance, wide.elevation = 173, 1.245, -20
    _, K, T, _ = calibration()
    corners = zone(K, T)
    fonts = font(25, True), font(21)
    path = OUT / (movie + ".mp4")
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
        "1444x616",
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
        str(path),
    ]
    with (
        mj.Renderer(t.m, height=480, width=800) as w,
        mj.Renderer(t.m, height=480, width=640) as top,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for spec in SECTIONS[movie]:
            draw_section(t, w, top, wide, corners, enc, spec, fonts)
    if enc.returncode:
        raise RuntimeError(f"ffmpeg returned {enc.returncode}")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("movie", choices=list(SECTIONS), nargs="?", default="refill")
    main(parser.parse_args().movie)
