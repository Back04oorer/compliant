"""Password-protected, loopback-only view of the cube run for the HTTPS ingress."""
import argparse
import base64
import hmac
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sim.piper_fast_grasp.monitor import catalog, snapshot
from .dashboard import DashboardHandler, ROOT

RUN = "lift20/d435_cube40_ik_01"
PAGES = {"/", "/index.html", "/fast-grasp", "/fast-grasp/", "/fast-grasp/style.css",
         "/fast-grasp/live.js", "/replays/d435_cube40_ik_01/student_replay.mp4"}


class SharedDashboard(DashboardHandler):
    def do_GET(self):
        supplied = self.headers.get("Authorization", "").encode("latin-1")
        if not hmac.compare_digest(supplied, self.server.authorization):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="NERO training"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        url = urlsplit(self.path)
        requested = parse_qs(url.query, keep_blank_values=True).get("run")
        if requested is not None and requested != [RUN]:
            self.send_error(404)
        elif url.path == "/api/fast-grasp/runs":
            rows = [dict(row, parent=None) for row in catalog(ROOT) if row["id"] == RUN]
            self.send_json(rows)
        elif url.path == "/api/fast-grasp":
            state = snapshot(ROOT, None, RUN)
            source = state.get("details", {}).get("source_checkpoint")
            if source:
                source.pop("parent", None)
                source.pop("parent_name", None)
            self.send_json(state)
        elif url.path in PAGES:
            super().do_GET()
        else:
            self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--password-file", type=Path, required=True)
    parser.add_argument("--allow-short-password", action="store_true", help="Allow a nonempty password shorter than 24 characters for this share")
    args = parser.parse_args()
    password = args.password_file.read_bytes().strip()
    if not password:
        parser.error("Expected a nonempty password")
    if len(password) < 24 and not args.allow_short_password:
        parser.error("Expected a generated password of at least 24 characters")
    with ThreadingHTTPServer(("127.0.0.1", 18768), SharedDashboard) as server:
        server.authorization = b"Basic " + base64.b64encode(b"nero:" + password)
        server.serve_forever()


if __name__ == "__main__":
    main()
