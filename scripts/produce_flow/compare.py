"""Overlay five actual banana lifts with two matched closed-loop simulations."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import bench as b
from .policy import OUT, load_head

CLOCK = np.arange(-140, 141, 2)
COLORS = ("#ac4923", "#566c94", "#00766e")
NAMES = ("r12 真机", "r12 仿真", "r13 仿真")


def profile(stamps, phases, z):
    j = phases.index("swing")
    u = z[phases.index("probe") : j + 12]
    t = (np.array(stamps) - stamps[j]) * 1000
    return np.interp(CLOCK, t, z), float(max(np.maximum.accumulate(u) - u))


def collect():
    b.init()
    jobs = b.suite("latest")
    actions = b.inputs(jobs, b.base.starts) @ load_head(OUT / "r13.npz")
    curves = []
    for rows, job, a in zip(b.recent(), jobs, actions, strict=True):
        if rows[0]["fruit"] != "banana":
            continue
        case = [
            profile(
                [r["monotonic"] for r in rows],
                [r["phase"] for r in rows],
                np.array([r["tip_z"] for r in rows]) * 1000,
            )
        ]
        for action in (None, a):
            result = b.run((job, action))
            assert result["ok"] and not result["retry"]
            actor = b.base.actor
            case.append(
                profile(
                    [r[0] for r in actor.flow_samples],
                    [x[0] for x in actor.history],
                    np.array([r[1][2] for r in actor.flow_samples]) * 1000,
                )
            )
        curves.append(case)
    z = np.array([[r[0] for r in case] for case in curves])
    dip = np.array([[r[1] for r in case] for case in curves])
    (OUT / "banana.json").write_text(
        json.dumps(
            {
                "ms": CLOCK.tolist(),
                "labels": NAMES,
                "height_mm": z.tolist(),
                "dip_mm": dip.tolist(),
            },
            ensure_ascii=False,
        )
    )
    return z.mean(0), dip.mean(0)


def render():
    height, dip = collect()
    print("mean dip (mm)", dip)
    paper = Image.new("RGB", (2260, 1070), "#f7f9fc")
    pen = ImageDraw.Draw(paper)
    muted = "#546882"

    def text(x, y, s, n=18, c="#142d42", bold=False, anchor="lm"):
        name = "Bold" if bold else "Regular"
        face = ImageFont.truetype(
            f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", 2 * n, index=2
        )
        pen.text((2 * x, 2 * y), s, font=face, fill=c, anchor=anchor)

    def line(pts, c, w=1):
        pen.line([(2 * x, 2 * y) for x, y in pts], fill=c, width=2 * w, joint="curve")

    text(34, 40, "试提接挥臂时，夹爪有没有往下掉？", 30, bold=True)
    text(
        34,
        83,
        "5 次香蕉试提的平均高度    /    以首条挥臂指令为 0 ms    /    两版仿真使用同一批实录起姿和控制间隔",
        18,
        muted,
    )
    ymax = 10 * np.ceil(height.max() / 10)

    def px(t):
        return 92 + (t + 140) * 2.48

    def py(z):
        return 424 - 274 * (z - 10) / (ymax - 10)

    for x in range(-120, 121, 40):
        line([(px(x), 150), (px(x), 424)], "#9db1c8" if x == 0 else "#e6ebf3")
        text(px(x), 447, str(x), 16, muted, anchor="mm")
    for y in np.arange(10, ymax + 1, 10):
        line([(92, py(y)), (787, py(y))], "#d5dee8")
        text(74, py(y), str(int(y)), 16, muted, anchor="rm")
    text(34, 124, "夹爪高度  /  mm", 16, muted)
    text(px(0) + 7, 132, "开始挥臂", 16, muted)
    text(786, 448, "ms", 15, muted)
    text(849, 148, "平均最大回落", 20, bold=True)
    for i, (c, label, arr, val) in enumerate(zip(COLORS, NAMES, height, dip)):
        line([(px(x), py(y)) for x, y in zip(CLOCK, arr)], c, 3)
        y = 195 + i * 89
        line([(848, y), (876, y)], c, 4)
        text(888, y, label, 18, c, bold=True)
        text(848, y + 36, f"{val:.2f} mm", 26, c, bold=True)
    text(
        34,
        501,
        "每次单独计算回落再取平均。真机高度由关节反馈推算，r13 仅在 MuJoCo 运行。",
        17,
        muted,
    )
    paper.resize((1130, 535), Image.Resampling.LANCZOS).save(OUT / "banana.png")


if __name__ == "__main__":
    render()
