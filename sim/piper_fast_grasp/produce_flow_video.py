"""Compare two policies on identical single-object resets, at real speed and 0.5x."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

import cv2
import mujoco
import numpy as np

from . import produce_flow as flow
from . import produce_arc_video as video

W, H = 800, 500
PANEL = 106
DARK, WHITE, MINT = video.DARK, video.WHITE, video.MINT
AMBER = (255, 188, 102)
MUTED = (157, 180, 197)
LINE = cv2.LINE_AA
label = video.label


@contextmanager
def writer(path, width, height):
    cmd = [str(Path(sys.executable).with_name('ffmpeg')), '-v', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '50',
           '-i', '-', '-an', '-c:v', 'libx264', '-threads', '3', '-preset', 'fast', '-crf', '16',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        yield lambda im: proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError('Video encoding failed')


def record(t, renderer, name, seed, policy, incline=False):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-.36, -.19, .21]
    cam.distance, cam.azimuth, cam.elevation = 1.17, 3, -14
    if incline:
        cam.azimuth, cam.elevation = 0, -8
    frames = {}
    carry = []
    tick = 0
    closed = None

    def capture(env, prop, phase):
        nonlocal tick, closed
        tick += 1
        if phase == 'close':
            closed = tick
            carry[:] = [env.d.site_xpos[env.tip].copy()]
        if len(env.motion) == len(carry) and phase == 'swing':
            carry.append(env.d.site_xpos[env.tip].copy())
        if tick % 2 or (closed is not None and tick-closed > 148):
            return
        renderer.update_scene(env.d, camera=cam)
        frames[tick] = (renderer.render().copy(), len(env.path))

    t.record = capture
    row, _ = t.trial(name, seed, policy)
    # Comparing a fixed placement should also show a toss with <5 cm rise.
    # Keep the original arc verdict in the report and display actual rise.
    if row['status'] != 'ok' or (not incline and not row['arc']):
        raise RuntimeError(f'Demo failed flight checks {row}')
    path = np.rint(video.project(renderer.scene, t.path)*W/video.W).astype(np.int32)
    speed = np.linalg.norm(t.motion, axis=1)
    assert len(speed)*10 == row['close_to_release_ms']
    if incline:
        assert len(carry) == len(speed)+1
        pixels = np.rint(video.project(renderer.scene, carry)*W/video.W).astype(np.int32)
        v = np.array(t.motion)
        horizontal, angles, _, low = flow.carry_profile(v)
        cm = np.cumsum(low*horizontal)*flow.toss.DT*100
        z = np.asarray(t.path)[:, 2]
        rise = np.maximum.accumulate(z-z[0])*100
        return row, frames, closed, path, speed, (pixels, angles, low, cm, rise)
    return row, frames, closed, path, speed, None


def draw_angle(out, inclination, time, count):
    _, angles, low, cm, rise = inclination
    x0, y0 = 170, H+77
    label(out, (18, H+31), 'FREE RISE' if count else 'PATH ANGLE', MUTED, .48)
    label(out, (625, H+31), 'UNDER 20 DEG', AMBER, .47)
    cv2.rectangle(out, (x0, y0-14), (x0+420, y0), (64, 53, 44), -1)
    cv2.line(out, (x0, y0), (x0+420, y0), MUTED, 1)
    for i, tm in enumerate(('0', '0.4 s', '0.8 s')):
        label(out, (x0+i*210-6, y0+20), tm, MUTED, .43)
    if time <= 0:
        return
    now = min(len(angles), time)-1
    if count:
        label(out, (18, H+66), f'{rise[count-1]:.1f} cm', WHITE, .64)
    else:
        label(out, (18, H+66), f'{angles[now]:.0f} deg', AMBER if low[now] else MINT, .64)
    label(out, (625, H+66), f'{cm[now]:.1f} cm', WHITE, .67)
    pts = [(x0+round(5.25*(i+1)), y0-round(angle*.7)) for i, angle in enumerate(angles[:time])]
    for i in range(1, len(pts)):
        cv2.line(out, pts[i-1], pts[i], AMBER if low[i] else MINT, 2, LINE)
    cv2.circle(out, pts[-1], 4, WHITE, -1, LINE)


def panel(run, index, new, slow):
    row, frames, closed, flight, speed, inclination = run
    time = index-closed
    framesrc, count = frames[index]
    color = MINT if new else AMBER
    out = np.full((H+PANEL, W, 3), DARK, np.uint8)
    out[:H] = framesrc
    if slow and inclination:
        pixels, _, low, _, _ = inclination
        for i in range(min(time, len(speed))):
            cv2.line(out, pixels[i], pixels[i+1], DARK, 6, LINE)
        for i in range(min(time, len(speed))):
            cv2.line(out, pixels[i], pixels[i+1], AMBER if low[i] else MINT, 3, LINE)
    if slow and count:
        for pt in flight[:count:2]:
            cv2.circle(out, pt, 4, DARK, -1, LINE)
            cv2.circle(out, pt, 2, WHITE if inclination else color, -1, LINE)
        cv2.circle(out, flight[0], 6, WHITE, 1, LINE)
    cv2.rectangle(out, (0, 0), (W, 41), DARK, -1)
    if inclination:
        title = 'NEW    /    UPWARD PPO' if new else 'BEFORE    /    FLOW PPO'
    else:
        title = 'NEW    /    SINGLE PPO' if new else 'BEFORE    /    STAGED'
    label(out, (20, 28), title, color, .65)
    label(out, (377, 28), row['name'].upper(), WHITE, .61)
    label(out, (610, 28), '0.5x    REPLAY' if slow else '1x    REAL TIME', WHITE, .58)
    cv2.line(out, (0, 42), (W-1, 42), color, 2)
    if inclination:
        draw_angle(out, inclination, time, count)
        return out
    label(out, (20, H+31), 'TIP SPEED', MUTED, .48)
    now = time-1
    if 0 <= now < len(speed):
        label(out, (20, H+66), f'{speed[now]:.2f} m/s', color, .6)
    elif time > 0:
        label(out, (20, H+66), 'RELEASED', color, .55)
    x0, y0 = 160, H+76
    cv2.line(out, (x0, y0), (x0+450, y0), MUTED, 1)
    label(out, (x0-7, y0+20), '0', MUTED, .43)
    label(out, (x0+198, y0+20), '0.5 s', MUTED, .43)
    label(out, (x0+424, y0+20), '1.0 s', MUTED, .43)
    if time > 0:
        pts = np.rint([(x0+4.5*(i+1), y0-v*38) for i, v in enumerate(speed[:time])]).astype(np.int32)
        cv2.polylines(out, [pts], False, color, 2, LINE)
        cv2.circle(out, pts[-1], 4, color, -1, LINE)
        label(out, (648, H+31), 'RELEASE' if time >= len(speed) else 'ELAPSED', MUTED, .48)
        label(out, (648, H+66), f'{min(time,len(speed))*10} ms', WHITE, .68)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--incline', action='store_true')
    args = p.parse_args()
    args.out = args.out or (flow.INCLINE if args.incline else flow.OUT)
    t0, t1 = (flow.Flow() if args.incline else flow.Measured()), flow.Flow()
    old = flow.direct.load(flow.OUT/'selected.npz') if args.incline else flow.direct.load(flow.PRIOR)['head']
    policy = flow.direct.load(args.out/'selected.npz')
    demos = []
    with mujoco.Renderer(t0.m, H, W) as r0, mujoco.Renderer(t1.m, H, W) as r1, \
            writer(args.out/'comparison.mp4', 2*W, H+PANEL) as compare, \
            writer(args.out/'flow.mp4', W, H) as single:
        for name in flow.ppo.NAMES:
            a = record(t0, r0, name, args.seed, old, args.incline)
            b = record(t1, r1, name, args.seed, policy, args.incline)
            assert a[2] == b[2] and a[0]['placement'] == b[0]['placement']
            demos.append(dict(previous=a[0], flow=b[0]))
            for slow in (False, True):
                for tick in sorted(a[1].keys() & b[1].keys()):
                    if slow and not -12 <= tick-a[2] <= len(a[4])+len(a[3])+5:
                        continue
                    left, right = panel(a, tick, False, slow), panel(b, tick, True, slow)
                    if not slow:
                        single(right[:H])
                    frame = np.hstack([left, right])
                    frame[:, W-2:W+2] = DARK
                    compare(frame)
                    if slow:
                        compare(frame)
            print(name, len(a[4])*10, len(b[4])*10, flush=True)
    (args.out/'demo.json').write_text(json.dumps(demos, indent=2))


if __name__ == '__main__':
    main()
