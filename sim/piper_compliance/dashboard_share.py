"""Serve selected training records behind the password-protected HTTPS dashboard."""
import argparse
import base64
import hmac
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from sim.piper_fast_grasp.monitor import catalog, snapshot
from . import dashboard

RUN = "lift20/d435_cube40_ik_01"
PAGES = {"/", "/index.html", "/fast-grasp", "/fast-grasp/", "/fast-grasp/style.css",
         "/fast-grasp/live.js"}
COLLECTIONS = {
    "/replays/d435_cube40_ik_01/": {RUN},
    "/replays/ppo_vertical_gpu_04/": {"lift20/ppo_vertical_gpu_04"},
    "/replays/d435_right_30hz/": {"lift20/d435_right_ppo_02"},
    "/replays/tcp_tracking_03/": {"tcp_tracking/lift20_domain_03"},
    "/comparisons/upper_ik_rl03_01/": {"lift20/upper_ik_01", "lift20/upper_rl03_01"},
}


class SharedDashboard(dashboard.DashboardHandler):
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
        shared = self.server.shared_runs
        if requested is not None and (len(requested) != 1 or requested[0] not in shared):
            self.send_error(404)
            return
        key = requested[0] if requested else RUN
        if url.path == "/api/fast-grasp/runs":
            rows = [row for row in catalog(dashboard.ROOT) if row["id"] in shared]
            for row in rows:
                if row["parent"] not in shared:
                    row.update(parent=None, changes=None)
            self.send_json(rows)
        elif url.path == "/api/fast-grasp":
            state = snapshot(dashboard.ROOT, None, key)
            source = state.get("details", {}).get("source_checkpoint")
            if source and source.get("parent") not in shared:
                source.pop("parent", None)
                source.pop("parent_name", None)
                state["details"]["changes"] = None
            self.send_json(state)
        elif url.path.startswith(("/media/fast-grasp/", "/media/policy/")):
            # The full dashboard defaults to the latest run, which might be private.
            self.path = url.path + "?" + urlencode({"run": key})
            super().do_GET()
        elif url.path in PAGES or any(url.path.startswith(prefix) and owners <= shared
                                      for prefix, owners in COLLECTIONS.items()):
            # The base handler serves only exact, registered file routes.
            super().do_GET()
        else:
            self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--password-file", type=Path, required=True)
    parser.add_argument("--shared-runs-file", type=Path,
                        help="Additional run IDs to share, one per line")
    parser.add_argument("--allow-short-password", action="store_true", help="Allow a nonempty password shorter than 24 characters for this share")
    args = parser.parse_args()
    password = args.password_file.read_bytes().strip()
    if not password:
        parser.error("Expected a nonempty password")
    if len(password) < 24 and not args.allow_short_password:
        parser.error("Expected a generated password of at least 24 characters")
    shared = {RUN}
    if args.shared_runs_file:
        shared.update(line.strip() for line in args.shared_runs_file.read_text().splitlines()
                      if line.strip())
    with ThreadingHTTPServer(("127.0.0.1", 18768), SharedDashboard) as server:
        server.authorization = b"Basic " + base64.b64encode(b"nero:" + password)
        server.shared_runs = frozenset(shared)
        server.serve_forever()


if __name__ == "__main__":
    main()
