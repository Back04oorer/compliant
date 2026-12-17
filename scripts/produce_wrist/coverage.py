"""Render the 25-position diagnostic as a chart. These are point tests, not areas."""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from scripts.produce_arc65.movie import font

from .policy import OUT


def render(group):
    r = json.loads((OUT / "r11_report.json").read_text())["grid"][group]
    img = Image.new("RGB", (1380, 828), "#F3F7F7")
    draw = ImageDraw.Draw(img)
    ink = "#112E37"
    muted = "#4B646B"
    fonts = {(n, b): font(n, b) for n in (19, 22, 25, 28, 35) for b in (True, False)}

    def write(x, y, s, n=22, b=False, c=ink, anchor="lm"):
        draw.text((x, y), s, fill=c, font=fonts[n, b], anchor=anchor)

    write(42, 52, "r11    /    抓取范围与方向测试", 35, True)
    write(1338, 54, "MuJoCo     1,800 次     /     位姿加噪声", 22, False, muted, "rm")
    draw.line((42, 95, 1338, 95), fill="#BBCBCF", width=2)

    def tile(val):
        return tuple(
            int(np.interp(val, [0.3, 0.55, 0.75, 1], vals))
            for vals in ([227, 247, 180, 38], [128, 204, 227, 150], [84, 138, 212, 143])
        )

    for x, key, title in [
        (42, "by_position_lift", "夹持抬高至少 7 cm"),
        (720, "by_position_success", "夹起并向 −Y 抛出超过 20 cm"),
    ]:
        grid = np.array(r[key])
        write(x, 142, title, 25, True)
        write(x + 613, 143, f"{grid.sum() / 18:.1f}%", 28, True, "#116E67", "rm")
        write(x, 192, "X  /  cm", 19, True, muted)
        for j, y in enumerate([-16.5, -9.0, -1.5, 6.0, 13.5]):
            write(x + 136 + 106 * j, 192, f"{y:g}", 19, False, muted, "mm")
        for i, xx in enumerate([-56.0, -48.5, -41.0, -33.5, -26.0]):
            write(x + 65, 254 + 81 * i, f"{xx:g}", 19, False, muted, "rm")
            for j in range(5):
                u = x + 84 + 106 * j
                v = 215 + 81 * i
                val = grid[i, j] / 72
                draw.rounded_rectangle(
                    (u, v, u + 102, v + 77), radius=6, fill=tile(val)
                )
                write(u + 51, v + 37, f"{val:.0%}", 25, True, ink, "mm")
        write(x + 610, 654, "Y  /  cm", 19, True, muted, "rm")
    draw.line((42, 688, 1338, 688), fill="#BBCBCF", width=2)
    write(
        42, 730, "每个测点 72 次，香蕉、胡萝卜和柠檬各 24 个朝向，每隔 15° 测一次。", 22
    )
    write(
        42,
        777,
        "坐标以右臂基座为原点，最上排是远端。本图按固定点测试，连续投料另用 FoundationPose 评估。",
        19,
        False,
        muted,
    )
    img.save(OUT / "coverage.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["wrist", "margin"])
    render(parser.parse_args().group)
