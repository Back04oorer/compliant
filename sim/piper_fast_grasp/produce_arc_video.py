"""Render full-speed single-object trials plus an annotated 1/4-speed release."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import mujoco
import numpy as np

from .produce_arc import Arc, OUT, ppo

W, H = 960, 600
WHITE = (247, 249, 250)
MINT = (109, 243, 208)
DARK = (18, 31, 43)


def project(scene, points):
    eye, other = scene.camera
    pos = (eye.pos+other.pos)*.5
    vec = np.array(points)-pos
    focal = H*eye.frustum_near/(eye.frustum_top-eye.frustum_bottom)
    scale = focal/(vec@eye.forward)
    return np.rint(np.column_stack((W/2+scale*(vec@np.cross(eye.forward, eye.up)),
                                    H/2-scale*(vec@eye.up)))).astype(np.int32)


def label(im, xy, s, color=WHITE, size=.55):
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def render(t, renderer, proc, name, seed, head):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-.36, -.19, .21]
    cam.distance, cam.azimuth, cam.elevation = 1.17, 3, -14
    replay = []
    count = 0

    def write(im, slow, path, rise):
        im = im.copy()
        if slow and path:
            pixels = project(renderer.scene, path)
            for pt in pixels[::2]:
                cv2.circle(im, pt, 4, DARK, -1, cv2.LINE_AA)
                cv2.circle(im, pt, 2, MINT, -1, cv2.LINE_AA)
            cv2.circle(im, pixels[0], 6, WHITE, 1, cv2.LINE_AA)
            peak = np.argmax(np.array(path)[:, 2])
            if peak and len(path) > peak+1:
                cv2.circle(im, pixels[peak], 6, MINT, 2, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (W, 48), DARK, -1)
        label(im, (22, 31), 'NERO    /    MUJOCO', MINT, .59)
        label(im, (409, 31), name.upper(), WHITE, .64)
        label(im, (762, 31), '0.25x    REPLAY' if slow else '1x    REAL TIME', WHITE, .59)
        if slow:
            cv2.rectangle(im, (0, H-44), (W, H), DARK, -1)
            label(im, (22, H-16), 'CENTER OF MASS    /    FREE FLIGHT', MINT)
            label(im, (666, H-16), f'RISE AFTER RELEASE    {rise*100:.1f} cm')
        proc.stdin.write(im.tobytes())

    def record(t, n, phase):
        nonlocal count
        count += 1
        if phase == 'finish' and count > 260:
            return
        if count % 2 and phase not in ('swing', 'transfer'):
            return
        renderer.update_scene(t.d, camera=cam)
        im = renderer.render()
        if count % 2 == 0:
            write(im, False, (), 0.)
        if phase in ('swing', 'transfer'):
            replay.append((im.copy(), list(t.path), t.rise))

    t.record = record
    row, _, _ = t.trial(name, seed, head)
    if not row['arc']:
        raise RuntimeError(f'Demo failed arc checks: {row}')
    start = next(i for i, (_, path, _) in enumerate(replay) if path)
    for i, (im, path, rise) in enumerate(replay):
        if start-14 <= i <= start+len(t.path)+9:
            write(im, True, path, rise)
            write(im, True, path, rise)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seed', type=int, default=510000)
    args = parser.parse_args()
    head = np.load(args.out/'selected.npz')['head']
    t = Arc()
    cmd = [str(Path(sys.executable).with_name('ffmpeg')), '-v', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '50',
           '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '16',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.out/'arc.mp4')]
    rows = []
    with mujoco.Renderer(t.m, H, W) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for name in ppo.NAMES:
            rows.append(render(t, renderer, proc, name, args.seed, head))
            print(name, rows[-1]['rise_m'], flush=True)
    if proc.returncode:
        raise RuntimeError('Video encoding failed')
    (args.out/'demo.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
