"""Main-thread display. Only render copies of poses, never the integration states."""
import time

import cv2
import mujoco as mj
import numpy as np

from .twin import DT

TITLE = "NERO   /   NEXT digital twin"
BG, PANEL, LINE = (26, 20, 15), (40, 32, 25), (67, 56, 45)
WHITE, MUTED = (247, 244, 230), (188, 171, 151)
REAL, NEXT = (220, 215, 68), (79, 165, 255)  # BGR


def label(img, x, y, text, color=WHITE, size=.53, weight=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


class Viewer:
    def __init__(self, twin, live):
        self.model = twin.model
        self.live, self.qa, self.sign = live, twin.qa, twin.sign
        self.pose = mj.MjData(self.model)
        for i, pos in enumerate((.038, -.038), 1):
            self.pose.joint(f"gripper_joint{i}").qpos[0] = pos
        self.renderer = mj.Renderer(self.model, height=400, width=440)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [-.19, 0, .32]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 68, -18, 1.25
        self.window = False

    def close(self):
        self.renderer.close()
        if self.window and cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(TITLE)

    def robot(self, q, color):
        self.pose.qpos[self.qa] = q
        mj.mj_forward(self.model, self.pose)
        r = self.renderer
        r.update_scene(self.pose, camera=self.cam)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        for g in r.scene.geoms[:r.scene.ngeom]:
            if g.type == mj.mjtGeom.mjGEOM_MESH:
                g.rgba[:3] = np.array(color[::-1])/300.
        return cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

    def draw(self, f, history):
        im = np.full((800, 1280, 3), BG, np.uint8)
        label(im, 22, 36, "NERO   /   NEXT", WHITE, .76, 2)
        label(im, 255, 35, "LIVE    READ ONLY" if self.live else "H5    REPLAY", REAL, .55, 2)
        label(im, 490, 35, f"SEG  {f.segment:02}      {f.steps*DT:6.2f} s     TAU  {self.sign:+d} x residual", MUTED)
        label(im, 975, 35, "R   realign       Q   exit", MUTED)
        for i, (name, color) in enumerate((("MEASURED   /   FK", REAL), ("NEXT   /   MuJoCo", NEXT))):
            x = 20+i*452
            im[56:500, x:x+440] = PANEL
            im[56:60, x:x+440] = color
            label(im, x+14, 87, name, color, .55, 2)
            im[100:500, x:x+440] = self.robot(f.q[i], color)
        im[56:500, 924:1260] = PANEL
        label(im, 942, 87, "JOINTS", WHITE, .55, 2)
        for x, title, col in ((986, "FK deg", REAL), (1072, "SIM deg", NEXT), (1172, "Nm in", MUTED)):
            label(im, x, 121, title, col, .48)
        for j, (a, b, tau) in enumerate(zip(*np.degrees(f.q[:2]), f.torque)):
            y = 151+28*j
            label(im, 942, y, f"J{j+1}", MUTED)
            for x, value, color in ((980, a, REAL), (1068, b, NEXT), (1168, tau, WHITE)):
                label(im, x, y, f"{value:+7.2f}", color, .50)
        im[340:341, 940:1244] = LINE
        label(im, 942, 373, "SEG RMSE", WHITE, .54, 2)
        label(im, 1072, 373, "TCP mm     J deg", MUTED, .49)
        for i, name in enumerate(("NEXT", "Zero load", "G - motor")):
            y = 408+32*i
            color = NEXT if i == 0 else WHITE
            label(im, 942, y, name, color)
            for x, val in zip((1072, 1168), f.rmse[i]):
                label(im, x, y, f"{val:7.2f}" if f.steps else "    --", color)
        err = np.linalg.norm(f.xyz[1]-f.xyz[0])*1000
        label(im, 22, 542, "TCP   /   last 3 s    (mm)", WHITE, .57, 2)
        label(im, 445, 542, "Measured", REAL, .55, 2)
        label(im, 580, 542, "NEXT", NEXT, .55, 2)
        label(im, 935, 542, f"Distance now    {err:6.2f} mm", WHITE, .6, 2)
        points = np.asarray(history)*1000
        for i, axis in enumerate("XYZ"):
            x = 20+i*418
            im[564:780, x:x+404] = PANEL
            label(im, x+16, 598, axis, WHITE, .68, 2)
            p = points[:, :, i]
            for k, color in enumerate((REAL, NEXT)):
                label(im, x+122+k*143, 598, f"{p[-1,k]:+8.2f}", color, .6, 2)
            mid = (p.max()+p.min())/2
            span = max(5, np.ptp(p)*.57)
            for y, value in ((626, mid+span), (690, mid), (754, mid-span)):
                im[y:y+1, x+78:x+388] = LINE
                label(im, x+7, y+5, f"{value:7.1f}", MUTED, .44)
            xs = x+387-np.arange(len(p)-1, -1, -1)*308/299
            for k, color in enumerate((REAL, NEXT)):
                ys = 690-64*(p[:, k]-mid)/span
                curve = np.column_stack((xs, ys)).astype(np.int32)
                cv2.polylines(im, [curve], False, color, 4 if k == 0 else 1, cv2.LINE_AA)
                cv2.circle(im, tuple(curve[-1]), 5 if k == 0 else 3, color, -1)
        return im

    def show(self, session, worker):
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        self.window = True
        cv2.resizeWindow(TITLE, 1152, 720)
        while not worker.done():
            start = time.monotonic()
            item = session.latest
            if item and start-item[2] < .25:
                im = self.draw(*item[:2])
                if self.live:
                    lag = (time.time_ns()-item[0].stamp)/1e6
                    label(im, 790, 542, f"{lag:.0f} ms", MUTED if lag < 100 else NEXT)
            else:
                im = np.full((800, 1280, 3), BG, np.uint8)
                label(im, 60, 340, "NERO   /   NEXT", REAL, 1., 2)
                label(im, 60, 405, "STALE" if item else session.message, WHITE, .8, 2)
                label(im, 60, 480, "Waiting for 50 continuous samples     /     Q to exit", MUTED)
            cv2.imshow(TITLE, im)
            key = cv2.waitKey(max(1, round(1000*(.04-time.monotonic()+start)))) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                session.reset.set()
