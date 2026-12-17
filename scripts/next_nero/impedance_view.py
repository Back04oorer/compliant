"""Offline side-by-side replay of one actual paired MuJoCo trajectory."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .twin import Twin

INK, MUTED, GRID = '#f0f5fa', '#b4c1d1', '#334456'
BG, PANEL = '#101922', '#1b2836'
COLORS = ('#ffb975', '#56e1cf')
W, H = 608, 334


@lru_cache(None)
def font(size, bold=False):
    face = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{face}.ttc', size, index=2)


def project(scene, xyz):
    camera = mj.mjv_averageCamera(*scene.camera)
    delta = xyz - camera.pos
    right = np.cross(camera.forward, camera.up)
    scale = H*camera.frustum_near/((camera.frustum_top-camera.frustum_bottom)*(delta@camera.forward))
    return W/2 + scale*(delta@right), H/2 - scale*(delta@camera.up)


def frames(data, index):
    twin = Twin()
    m = twin.model
    twin.initialize(data['cmd'][index], np.zeros(7))
    d = twin.states[1]
    mj.mj_forward(m, d)
    target = d.site_xpos[twin.tip].copy()
    camera = mj.MjvCamera()
    camera.lookat[:] = target + [.012, 0., .03]
    camera.azimuth, camera.elevation, camera.distance = 68, -12, .33
    traces = [{key: data[f'{name}_{key}'][:, index] for key in ('q', 'k', 'xyz')}
              for name in ('fixed', 'adaptive')]
    errors = [np.linalg.norm(t['xyz'], axis=1) for t in traces]
    with mj.Renderer(m, height=H, width=W) as renderer:
        duration = len(errors[0])*.01
        for frame in range(len(errors[0])//2):
            i = 2*frame+1
            im = Image.new('RGB', (1280, 800), BG)
            draw = ImageDraw.Draw(im)

            def text(x, y, s, size=20, color=INK, bold=False, anchor='lm'):
                draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

            text(24, 36, 'NERO   /   受推与回位', 30, bold=True)
            text(366, 37, 'MuJoCo 仿真   ·   单次轨迹   ·   0.5 倍速', 19, MUTED)
            phase = '固定目标' if i < 50 else ('向上施力  10 N' if i < 100 else f'撤力后  {(i-99)*.01:.2f} s')
            text(1256, 36, phase, 25, INK, True, 'rm')
            for j, (tr, color) in enumerate(zip(traces, COLORS)):
                x = 24+j*624
                draw.rectangle((x, 78, x+W, 526), fill=PANEL)
                draw.rectangle((x, 78, x+W, 82), fill=color)
                text(x+16, 110, ['固定刚度', 'NEXT 自适应回位'][j], 23, color, True)
                text(x+W-16, 110, f"KP   {tr['k'][i]*100:.0f}%", 22, INK, True, 'rm')
                d.qpos[twin.qa] = tr['q'][i]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=camera)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                pic = Image.fromarray(renderer.render())
                overlay = ImageDraw.Draw(pic)
                tx, ty = project(renderer.scene, target)
                px, py = project(renderer.scene, d.site_xpos[twin.tip])
                overlay.line((tx-55, ty, tx+55, ty), INK, 2)
                overlay.ellipse((tx-7, ty-7, tx+7, ty+7), outline=INK, width=2)
                overlay.line((tx, ty, px, py), color, 3)
                overlay.ellipse((px-6, py-6, px+6, py+6), fill=color, outline=BG, width=2)
                if 50 <= i < 100:
                    ax, ay = px-87, py
                    overlay.line((ax, ay+20, ax, ay-40), '#ffe889', 5)
                    overlay.polygon([(ax-10, ay-32), (ax+10, ay-32), (ax, ay-50)], '#ffe889')
                im.paste(pic, (x, 138))
                text(x+16, 498, '夹爪中心距起点', 19, MUTED)
                text(x+W-16, 496, f'{errors[j][i]:.2f} mm', 29, color, True, 'rm')
            text(24, 556, '距起点  /  mm', 18, MUTED)
            text(1256, 556, '白圈为起点，彩点为夹爪中心', 17, MUTED, anchor='rm')
            def time_x(t):
                return 80 + 1160*t/duration
            draw.rectangle((time_x(.5), 590, time_x(1), 740), '#3b3635')
            for y in (0, 10, 20, 30):
                draw.line((80, 740-5*y, 1240, 740-5*y), GRID)
                text(63, 740-5*y, str(y), 16, MUTED, anchor='rm')
            for t in np.arange(0, duration+.01, .5):
                text(time_x(t), 767, f'{t:g} s', 16, MUTED, anchor='mm')
            text(time_x(.75), 603, '施力', 16, '#ffe1b6', anchor='mm')
            draw.line((time_x(3), 590, time_x(3), 740), MUTED, 1)
            text(time_x(3)+8, 604, '撤力后 2 s', 16, MUTED)
            for err, color in zip(errors, COLORS):
                draw.line([(time_x(.01*(k+1)), 740-5*err[k]) for k in range(i+1)], color, 4)
            xnow = time_x((i+1)*.01)
            draw.line((xnow, 590, xnow, 740), INK, 2)
            yield im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--ffmpeg', default='.venv-lift/bin/ffmpeg')
    args = parser.parse_args()
    with np.load(args.folder/'axis10.npz') as data:
        # +Z push at the fourth of the twelve recorded poses.
        with subprocess.Popen([args.ffmpeg, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
                               'rgb24', '-s', '1280x800', '-r', '25', '-i', '-', '-vcodec', 'libx264',
                               '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                               str(args.folder/'replay.mp4')], stdin=subprocess.PIPE) as proc:
            for frame, image in enumerate(frames(data, 20)):
                proc.stdin.write(image.tobytes())
                if frame == 149:
                    image.save(args.folder/'two_seconds.png')
                    for _ in range(25):
                        proc.stdin.write(image.tobytes())
            for _ in range(38):
                proc.stdin.write(image.tobytes())
            image.save(args.folder/'end.png')
        if proc.returncode:
            raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    main()
