"""Real-time single-mat viewer and uncut 50 fps recording."""
from contextlib import contextmanager, ExitStack
from time import perf_counter, sleep

import cv2
import mujoco

from .produce_flow import ppo, toss
from .produce_flow_video import writer, DARK, WHITE, MINT, AMBER, MUTED, label

W, H = 960, 640


def overlay(im, table, feeder, live):
    cv2.rectangle(im, (0, 0), (W, 48), DARK, -1)
    cv2.rectangle(im, (0, H-65), (W, H), DARK, -1)
    label(im, (18, 31), 'NERO   /   CONTINUOUS PPO', MINT, .62)
    label(im, (436, 31), 'SIM    %05.2f s' % (table.clock*toss.DT), WHITE, .60)
    label(im, (745, 31), f'TRAY    {table.passed} / {table.completed}', WHITE, .62)
    item = table.active or table.waiting
    name = f'#{item.index:02d}   {item.name.upper()}' if item else 'STANDBY'
    label(im, (18, H-38), name, WHITE, .59)
    phase = 'THROW' if table.phase == 'swing' else table.phase.upper()
    label(im, (280, H-38), phase, MINT, .57)
    if feeder.count and table.completed == feeder.count:
        msg = 'RUN COMPLETE'
    elif table.waiting:
        msg = 'ON MAT    '+table.waiting.name.upper()
    elif feeder.request:
        msg = 'QUEUED    '+feeder.request.upper()
    elif feeder.count and table.supplied >= feeder.count:
        msg = 'LAST ITEM'
    else:
        msg = 'AUTO FEED' if feeder.auto else 'MANUAL FEED'
    label(im, (600, H-38), msg, AMBER, .57)
    hint = ('1  Banana      2  Carrot      3  Lemon          A  Auto on/off          Q  Quit'
            if live else '100 Hz control      /      1x real time      /      Single mat   +   automatic refill')
    label(im, (18, H-12), hint, MUTED, .48)


@contextmanager
def window(feeder):
    import glfw
    from OpenGL import GL as gl

    if not glfw.init():
        raise RuntimeError('A graphical session is required for --view')
    try:
        win = glfw.create_window(W, H, 'NERO | Continuous PPO | MuJoCo', None, None)
        if not win:
            raise RuntimeError('Could not create GLFW window')
        glfw.make_context_current(win)
        glfw.swap_interval(0)

        def key(win, code, scancode, action, mods):
            if action != glfw.PRESS:
                return
            if code in (glfw.KEY_Q, glfw.KEY_ESCAPE):
                glfw.set_window_should_close(win, True)
            elif code == glfw.KEY_A:
                feeder.auto = not feeder.auto
            elif glfw.KEY_1 <= code <= glfw.KEY_3:
                feeder.auto = False
                feeder.request = ppo.NAMES[code-glfw.KEY_1]

        def show(frame):
            glfw.make_context_current(win)
            width, height = glfw.get_framebuffer_size(win)
            zoom = min(width/W, height/H)
            if zoom > 0:
                gl.glViewport(0, 0, width, height)
                gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                gl.glWindowPos2i(round((width-W*zoom)/2), round((height+H*zoom)/2))
                gl.glPixelZoom(zoom, -zoom)
                gl.glDrawPixels(W, H, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, frame)
                glfw.swap_buffers(win)
            glfw.poll_events()
            return not glfw.window_should_close(win)

        glfw.set_key_callback(win, key)
        glfw.make_context_current(None)
        yield show
    finally:
        glfw.terminate()


@contextmanager
def display(table, feeder, path):
    with ExitStack() as stack:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            write = stack.enter_context(writer(path, W, H))
        else:
            show = stack.enter_context(window(feeder))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [-.36, -.19, .20]
        cam.distance, cam.azimuth, cam.elevation = 1.19, 1, -15
        renderer = stack.enter_context(mujoco.Renderer(table.m, H, W))
        deadline = perf_counter()

        def frame(t):
            nonlocal deadline
            if not path:
                deadline = max(deadline+toss.DT, perf_counter()-.05)
                sleep(max(0., deadline-perf_counter()))
            if t.clock % 2:
                return True
            renderer.update_scene(t.d, camera=cam)
            im = renderer.render()
            overlay(im, t, feeder, not path)
            if path:
                write(im)
                return True
            return show(im)

        yield frame
