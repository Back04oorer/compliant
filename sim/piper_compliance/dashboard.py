"""Serve the NERO Fast Grasp training dashboard."""
import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).with_name("web")


def public_files():
    # Exact routes prevent exposing repository files, checkpoints or directory listings.
    page = WEB / "fast-grasp.html"
    files = {
        "/": page,
        "/index.html": page,
        "/fast-grasp": page,
        "/fast-grasp/": page,
        "/fast-grasp/style.css": WEB / "fast-grasp.css",
        "/fast-grasp/live.js": WEB / "fast-grasp.js",
    }
    recording = ROOT / "outputs/lift20/ppo_vertical_gpu_04/replays/grasp.mp4"
    comparison = ROOT / "outputs/comparisons/upper_ik_rl03_01"
    if (comparison / "report.html").is_file() and not comparison.is_symlink():
        prefix = "/comparisons/upper_ik_rl03_01/"
        for route, name in (("", "report.html"), ("cases.csv", "cases.csv")):
            path = comparison / name
            if path.is_file() and path.resolve().is_relative_to(comparison.resolve()):
                files[prefix + route] = path
    if recording.is_file():
        files["/replays/ppo_vertical_gpu_04/"] = WEB / "original-range-replay.html"
        files["/replays/ppo_vertical_gpu_04/grasp.mp4"] = recording
    cube_replay = ROOT / "outputs/pose_student/d435_cube40_ik_01/student_replay.mp4"
    if cube_replay.is_file() and cube_replay.resolve() == cube_replay:
        files["/replays/d435_cube40_ik_01/student_replay.mp4"] = cube_replay
    d435 = ROOT / "outputs/pose_student/d435_right_30hz"
    recordings = ("top_replay.mp4", "student_replay.mp4")
    if all((d435 / name).is_file() and (d435 / name).resolve().is_relative_to(d435.resolve())
           for name in recordings) and not d435.is_symlink():
        prefix = "/replays/d435_right_30hz/"
        files[prefix] = WEB / "d435-replay.html"
        files.update({prefix + name: d435 / name for name in recordings})
    prefix = "/replays/tcp_tracking_03/"
    paired = ROOT / "outputs/tcp_tracking/lift20_domain_03/paired_30"
    if (paired / "metrics.json").is_file():
        files[prefix] = WEB / "paired-tracking.html"
        files[prefix + "compare.js"] = WEB / "paired-tracking.js"
        files[prefix + "compare.css"] = WEB / "paired-tracking.css"
        files[prefix + "metrics.json"] = paired / "metrics.json"
        for number in range(1, 31):
            name = f"case_{number:02d}.webm"
            files[prefix + name] = paired / name
    return files


class DashboardHandler(BaseHTTPRequestHandler):
    def send_json(self, body, status=200):
        encoded = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(encoded)

    def do_HEAD(self):
        self.do_GET()

    def policy_stream(self, route, run_dir, key):
        from sim.piper_fast_grasp.monitor import select_run
        selected = select_run(ROOT, run_dir, key)
        name = 'policy_side.jpg' if route.endswith('/side.mjpg') else 'policy_top.jpg'
        path = selected.path/name if selected else None
        if path is None or not path.is_file() or not path.resolve().is_relative_to(selected.path):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        if self.command == 'HEAD':
            return
        stamp = None
        last = monotonic()
        try:
            while monotonic()-last < 5:
                current = path.stat().st_mtime_ns
                if current != stamp:
                    frame = path.read_bytes()
                    header = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n'
                    self.wfile.write(header.encode() + frame + b'\r\n')
                    self.wfile.flush()
                    stamp, last = current, monotonic()
                sleep(.008)
            self.wfile.write(b'--frame--\r\n')
        except (BrokenPipeError, ConnectionResetError, FileNotFoundError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        route = url.path
        key = parse_qs(url.query, keep_blank_values=True).get('run', [None])[0]
        run_dir = getattr(self.server, 'run_dir', None)
        if route in ('/media/policy/side.mjpg', '/media/policy/top.mjpg'):
            self.policy_stream(route, run_dir, key)
            return
        if route in ('/api/fast-grasp', '/api/fast-grasp/runs'):
            from sim.piper_fast_grasp.monitor import catalog, snapshot
            try:
                body = catalog(ROOT, run_dir) if route.endswith('/runs') else snapshot(ROOT, run_dir, key)
                self.send_json(body)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({'error': '训练记录暂不可用'}, 503)
            return
        files = public_files()
        path = files.get(route)
        if route.startswith('/media/fast-grasp/'):
            from sim.piper_fast_grasp.monitor import media
            path = media(ROOT, route, run_dir, key)
            if path and path.suffix == '.jpg' and path.is_file():
                frame = path.read_bytes()  # Writer replaces this file between frames.
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(frame)))
                self.end_headers()
                if self.command != 'HEAD':
                    self.wfile.write(frame)
                return
        if path is None or not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                first, last = match.groups()
                if first:
                    start, end = int(first), min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
                    if int(last) == 0:
                        start = size
            else:
                start = size
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            try:
                with path.open("rb") as source:
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        block = source.read(min(65536, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Browser seeking cancels in-flight media requests.

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--run-dir", type=Path, help="Include this output directory and open it by default")
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), DashboardHandler) as server:
        server.run_dir = args.run_dir.resolve() if args.run_dir else None
        print(f"NERO Fast Grasp dashboard: http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
