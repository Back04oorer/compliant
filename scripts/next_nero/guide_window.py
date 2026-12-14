"""Legion desktop viewer. Only receives display data and returns R/Q keystrokes."""
import json
from pathlib import Path
import socket
import sys
import time

import cv2
from PyQt5.QtCore import QRectF, Qt, QTimer, QPointF
from PyQt5.QtGui import QColor, QFont, QImage, QPainter
from PyQt5.QtWidgets import QApplication, QWidget
from guide import DemoClock, MOVES, REHEARSAL, cue

WIDTH, HEIGHT = 1120, 724
WHITE, TEAL, MUTED = "#f4f9ff", "#64eed0", "#b1c6da"
MOVIE = Path(__file__).resolve().parents[2]/"docs/NERO-NEXT-wide.mp4"
STATES = {"preview": ("离线预览", TEAL), "preview_pause": ("预览暂停", "#ffcd83"),
          "complete": ("上段完成", TEAL),
          "ready": ("示范中", TEAL), "record": ("正在录制", "#ff887c"),
          "armed": ("等待起动", "#ffcd83"), "armed_missing": ("等待信号", "#ffcd83"),
          "pause": ("已暂停", "#ffcd83"), "waiting": ("等待信号", "#ffcd83"),
          "missing": ("等待数据", "#ffcd83")}


class Clip:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        self.next_index = 0
        self.image = None

    def read(self, index):
        if not self.cap.isOpened():
            return None
        if self.next_index == index+1:
            return self.image
        if not self.next_index <= index < self.next_index+10:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.next_index = index
        while self.next_index < index and self.cap.grab():
            self.next_index += 1
        ok, frame = self.cap.read()
        if not ok or frame.shape[:2] != (520, 848):
            self.cap.release()
            return None
        self.next_index = index+1
        crop = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.image = QImage(crop.data, 848, 520, crop.strides[0], QImage.Format_RGB888).copy()
        return self.image


class Window(QWidget):
    def __init__(self, sock, clip):
        super().__init__()
        self.sock, self.clip = sock, clip
        self.samples, self.mode, self.state, self.hz = 0, "mit", "waiting", 0
        self.recorded = None
        self.spans = None
        self.last = time.monotonic()
        self.clock = DemoClock()
        self.frame = None
        self.image = None
        self.setWindowTitle("NEXT  ·  NERO 右从臂动作示范")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self.setMinimumSize(640, 414)
        size = QApplication.primaryScreen().availableGeometry()
        scale = min(1, size.width()*.93/WIDTH, size.height()*.89/HEIGHT)
        self.resize(int(WIDTH*scale), int(HEIGHT*scale))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(32)

    def tick(self):
        prev = (self.samples, self.mode, self.state, self.hz)
        while True:
            try:
                data = self.sock.recv(512)
            except BlockingIOError:
                break
            except OSError:
                data = b""
            if not data:
                QApplication.quit()
                return
            packet = json.loads(data)
            self.samples, self.mode, self.state, self.hz = packet[:4]
            self.recorded = packet[4] if len(packet) > 4 else None
            self.spans = packet[5] if len(packet) > 5 else None
            self.last = time.monotonic()
        now = time.monotonic()
        if now-self.last > 1.:
            self.state, self.hz = "missing", 0.
        frame = self.clock.frame(now, self.samples, self.state)
        if frame != self.frame:
            self.image = self.clip.read(frame)
        if frame != self.frame or prev != (self.samples, self.mode, self.state, self.hz):
            self.frame = frame
            self.update()

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key_Q:
            self.close()
        elif event.key() == Qt.Key_R:
            try:
                self.sock.send(b"r")
            except OSError:
                pass
        elif event.key() == Qt.Key_F:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif event.key() == Qt.Key_Escape:
            self.showNormal()

    def closeEvent(self, event):
        try:
            self.sock.send(b"q")
        except BlockingIOError:
            event.ignore()
        except OSError:
            event.accept()
        else:
            # Wait for the recorder to consume Q and close its socket before exiting.
            event.ignore()
            self.hide()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#0e1b29"))
        s = min(self.width()/WIDTH, self.height()/HEIGHT)
        p.translate((self.width()-WIDTH*s)/2, (self.height()-HEIGHT*s)/2)
        p.scale(s, s)

        def text(x, y, label, size, color=WHITE, bold=False, align="left"):
            font = QFont("Noto Sans CJK SC")
            font.setPixelSize(size)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QColor(color))
            width = p.fontMetrics().horizontalAdvance(label)
            adj = {"left": 0, "center": .5, "right": 1}[align]
            p.drawText(QPointF(x-adj*width, y), label)

        def box(x, y, w, h, color, r=6):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(x, y, w, h), r, r)

        label, color = STATES[self.state]
        preview = self.state.startswith("preview")
        step = cue(self.samples, preview=preview)
        waiting = self.state in ("waiting", "missing", "armed_missing")
        rehearsal = self.state in REHEARSAL
        elapsed = (self.samples if self.recorded is None else self.recorded)//100
        text(32, 44, "NEXT", 28, TEAL, True)
        text(130, 43, "右从臂    /    " + self.mode.upper(), 19, MUTED)
        text(519, 43, "NERO  七轴仿真示范", 19, MUTED, True)
        if not preview:
            text(891, 43, f"有效采样  {self.hz:.0f} Hz", 19, MUTED, False, "right")
        box(933, 15, 156, 40, "#253446", 20)
        box(953, 30, 11, 11, color, 5.5)
        text(978, 43, label, 20, color, True)
        box(0, 70, WIDTH, 1, "#34485c")
        box(387, 93, 704, 432, "#2f4057", 0)
        if self.image is not None:
            p.drawImage(QRectF(387, 93, 704, 432), self.image)
        else:
            text(739, 310, "示范视频不可用，请参考左侧提示", 22, MUTED, False, "center")
        text(32, 122, f"第 {step['lap']:02d} 轮     /     动作 {step['index']+1:02d}  ·  {len(MOVES)}", 21, TEAL, True)
        text(30, 202, step["name"], 54, WHITE, True)
        text(33, 249, step["hint"], 19, MUTED)
        if rehearsal:
            prompt = "等待信号" if waiting else "跟着示范动" if self.state == "armed" else "按 R 准备"
            text(30, 337, prompt, 44, "#ffcf86", True)
        else:
            text(30, 342, f"{step['remaining']:02d}", 72, TEAL if not waiting else MUTED, True)
            if not preview:
                text(132, 303, f"示范  {step['repeat']} / {step['repeats']}", 19, TEAL, True)
            text(131, 338, "秒后换动作" if preview else "秒后自动暂停", 22, MUTED)
        box(33, 367, 320, 8, "#34485c", 4)
        if step["fraction"] > 0:
            box(33, 367, 320*step["fraction"], 8, TEAL, 4)
        text(32, 422, "下一步", 20, MUTED)
        text(128, 422, step["following"], 26, WHITE, True)
        if waiting:
            hint = "请检查右从臂反馈和控制模式"
        elif self.state == "armed":
            hint = "从臂运动后自动开录，保持空载"
        elif preview:
            hint = "仅预览，不连接机械臂"
        elif elapsed >= 600:
            hint = "已满 10 分钟，可按 Q 保存"
        elif rehearsal:
            hint = f"循环示范中，待录 {step['remaining']} 秒"
        else:
            hint = step["tip"] + "，保持空载"
        text(32, 489, hint, 20, "#ffcf86", True)
        text(32, 521, "按现场空间缩小幅度，勿追求极限", 18, MUTED)
        box(0, 546, WIDTH, 1, "#34485c")
        if preview:
            text(32, 590, "示范重点", 20, WHITE, True)
            text(32, 623, "金色标出重点关节", 16, MUTED)
        else:
            text(32, 584, "上段角度跨度" if rehearsal else "本段角度跨度", 19, WHITE, True)
            text(32, 620, "本次单段最大", 17, MUTED)
        for i in range(7):
            x = 200 + i*128
            focus = i+1 in step["focus"]
            color = "#ffcf86" if focus else WHITE
            box(x, 560, 119, 80, "#3b3230" if focus else "#192b3d", 8)
            if preview:
                text(x+59, 595, f"J{i+1}", 24, color, True, "center")
                text(x+59, 623, "重点" if focus else "—", 16, color if focus else MUTED, False, "center")
            else:
                text(x+10, 588, f"J{i+1}", 17, color, True)
                for row in range(2):
                    val = f"{self.spans[row][i]:.1f}°" if self.spans and self.recorded else "—"
                    text(x+107, 588+row*32, val, 19 if not row else 17,
                         color if not row else MUTED, not row, "right")
        p.translate(0,104)
        box(0, 550, WIDTH, 70, "#152536", 0)
        action = {"preview":"暂停", "preview_pause":"继续", "record":"暂停录制",
                  "armed":"取消等待", "armed_missing":"取消等待",
                  "missing":"暂停录制"}.get(self.state, "准备录制")
        for x, k, value in [(32, "R", action), (209, "Q", "退出" if preview else "保存退出"), (390, "F", "全屏")]:
            box(x, 567, 38, 35, "#30455c")
            text(x+19, 593, k, 21, TEAL, True, "center")
            text(x+50, 592, value, 18, WHITE)
        text(1087, 593, ("预览  " if preview else "本次采集  ")+f"{elapsed//60:02d}:{elapsed%60:02d}",
             26, WHITE, True, "right")
        p.end()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    app = QApplication([])
    channel = socket.socket(fileno=int(sys.argv[1]))
    channel.setblocking(False)
    window = Window(channel, Clip(MOVIE))
    window.show()
    sys.exit(app.exec_())
