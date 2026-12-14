"""Command-line entry point for the shared calibration package."""

import argparse
import json

from . import __version__


def main():
    from .config import DEFAULT_PRESET, LENS_MODELS, PIXEL_FORMATS, PRESETS, load_board

    parser = argparse.ArgumentParser(description="Shared ChArUco intrinsic and stereo calibration")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    upgrade = commands.add_parser("upgrade-session", help="Back up and upgrade an existing session")
    upgrade.add_argument("session")
    upgrade.add_argument("--exclude-training", action="append", default=[], metavar="CAPTURE_ID")
    upgrade.add_argument("--reason", help="Reason for excluding the specified training captures")
    reprocess = commands.add_parser(
        "reprocess-session", help="Re-detect originals and fit into a separate new session"
    )
    reprocess.add_argument("session", help="Read-only source session (version 3)")
    reprocess.add_argument("--output", required=True, help="New destination; must not already exist")
    for name in ("calibrate", "validate"):
        command = commands.add_parser(name)
        command.add_argument("session", help="Recorded session directory")
    physical = commands.add_parser(
        "physical", help="Triangulated board and reference-length diagnostics"
    )
    physical.add_argument("session")
    physical.add_argument(
        "--references", help="JSON list of independent corner-length measurements in mm"
    )
    for name in ("intrinsics", "stereo"):
        command = commands.add_parser(name, help=f"Fit {name} from image folders")
        command.add_argument("--board", choices=PRESETS, default=DEFAULT_PRESET)
        command.add_argument(
            "--board-json", help="BoardConfig JSON or board manifest; overrides --board"
        )
        command.add_argument(
            "--model",
            choices=LENS_MODELS,
            required=True,
            help="Explicit lens model; rational is an advanced 8-coefficient pinhole model",
        )
        command.add_argument("--output", required=True)
        if name == "intrinsics":
            command.add_argument(
                "--images", required=True, help="Single-camera images at one resolution"
            )
        else:
            command.add_argument("--left-images", required=True)
            command.add_argument("--right-images", required=True)
            command.add_argument("--left-params")
            command.add_argument("--right-params")
    rgb = commands.add_parser("realsense", help="Guided D435i RGB intrinsics (A4 pinhole)")
    rgb.add_argument("--serial", required=True, help="Exact D435i serial from librealsense")
    rgb.add_argument("--port", type=int, default=8765)
    rgb.add_argument("--output", default="sessions/realsense")
    rgb.add_argument("--no-browser", action="store_true")
    gui = commands.add_parser("gui", help="Open the local guided calibration dashboard")
    source = gui.add_mutually_exclusive_group()
    source.add_argument("--session", help="Resume an existing session, initially paused")
    source.add_argument("--replay", help="Read-only replay of saved images and results")
    gui.add_argument("--camera", default="0", help="Video index or /dev/v4l/by-id device path")
    gui.add_argument("--width", type=int, default=None,
                     help="Full side-by-side width (default: the camera's largest stereo mode)")
    gui.add_argument("--height", type=int, default=None,
                     help="Image height (default: the camera's largest stereo mode)")
    gui.add_argument("--fps", type=int, default=30)
    gui.add_argument(
        "--pixel-format", choices=PIXEL_FORMATS,
        help="Camera stream format (default MJPG). YUYV is uncompressed but slower "
             "(5 FPS at 2560x720 on the tested camera). An existing session keeps its own "
             "format, except for an --inspection-log diagnostic recording.",
    )
    gui.add_argument("--board", choices=PRESETS, default=DEFAULT_PRESET)
    gui.add_argument("--board-json", help="Custom board manifest; overrides --board")
    gui.add_argument("--model", choices=LENS_MODELS, default="fisheye")
    gui.add_argument("--output", default="sessions", help="Directory for new sessions")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")
    gui.add_argument(
        "--diagnostic-guide", action="store_true",
        help="Guide four edge holds against saved check positions; implies inspection log and images",
    )
    gui.add_argument(
        "--stream-only",
        action="store_true",
        help="Keep live camera video without running board detection; capture starts paused",
    )
    gui.add_argument(
        "--inspection-log",
        nargs="?",
        const="auto",
        help="Record under SESSION/diagnostics/runs (or an explicit new directory)",
    )
    gui.add_argument(
        "--inspection-images",
        action="store_true",
        help="Also save full-resolution lossless PNGs for each reading; requires --inspection-log",
    )
    compare = commands.add_parser(
        "compare-recordings",
        help="Compare two diagnostic recordings of one static pose (e.g. MJPG versus YUYV)",
    )
    compare.add_argument("first", help="Recording directory containing readings.jsonl")
    compare.add_argument("second", help="Recording directory containing readings.jsonl")
    board_parser = commands.add_parser("board", help="Generate a true-size A4 ChArUco PDF")
    board_parser.add_argument("--preset", choices=PRESETS, default=DEFAULT_PRESET)
    board_parser.add_argument(
        "--output", help="Output PDF path (default: output/pdf/charuco-PRESET.pdf)"
    )
    args = parser.parse_args()
    from .session import Session, fit_snapshot

    if args.command == "compare-recordings":
        from .format_comparison import compare_recordings
        print(json.dumps(compare_recordings(args.first, args.second), indent=2))
        return

    if args.command == "upgrade-session":
        from .upgrade import upgrade_session
        print(json.dumps(upgrade_session(args.session, exclude_training=args.exclude_training,
                                         reason=args.reason), indent=2))
        return

    if args.command == "reprocess-session":
        import sys

        from .reprocessing import reprocess_session

        previous = None

        def progress(value):
            nonlocal previous
            step = (value["stage"], value["completed_checks"] // 10)
            if step != previous:
                print(f"{value['stage']}: {value['completed_checks']}/{value['total_checks']}",
                      file=sys.stderr, flush=True)
                previous = step

        print(json.dumps(reprocess_session(args.session, args.output, progress=progress), indent=2))
        return

    if args.command in ("intrinsics", "stereo"):
        from .offline import fit_pairs, fit_single

        board = load_board(args.board_json) if args.board_json else PRESETS[args.board]
        if args.command == "intrinsics":
            report = fit_single(args.images, args.output, board, args.model)
        else:
            report = fit_pairs(
                args.left_images,
                args.right_images,
                args.output,
                board,
                args.model,
                left_params=args.left_params,
                right_params=args.right_params,
            )
        print(json.dumps(report, indent=2))
        return

    if args.command == "board":
        from pathlib import Path

        from .boards import pdf

        path = Path(args.output or f"output/pdf/charuco-{args.preset}.pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pdf(PRESETS[args.preset]))
        print(path.resolve())
        return

    if args.command == "realsense":
        from .mono_web import serve

        if not args.serial.isdecimal() or not 1 <= args.port <= 65535:
            parser.error("Provide a numeric D435i serial and a valid port.")
        serve(args.serial, args.output, args.port, args.no_browser)
        return

    if args.command == "gui":
        import threading
        import webbrowser

        import uvicorn

        from .config import CameraConfig
        from .controller import Controller
        from .web import create_app
        from .workspace import Workspace

        if not 0 < args.port < 65536:
            parser.error("Port must be between 1 and 65535.")
        if args.diagnostic_guide:
            if not args.session or args.stream_only:
                parser.error("--diagnostic-guide requires --session and live board detection.")
            args.inspection_log = args.inspection_log or "auto"
            args.inspection_images = True
        if args.inspection_images and not args.inspection_log:
            parser.error("--inspection-images requires --inspection-log.")
        if args.stream_only and args.inspection_log:
            parser.error("--stream-only cannot record board inspection; omit --inspection-log.")
        if args.stream_only and not (args.session or args.replay):
            parser.error("--stream-only requires --session or --replay.")
        session = (
            Session(args.session or args.replay, readonly=bool(args.replay))
            if args.session or args.replay
            else None
        )
        device = int(args.camera) if args.camera.isdigit() else args.camera
        if args.inspection_log and session is None:
            parser.error("--inspection-log requires --session or --replay.")
        board = load_board(args.board_json) if args.board_json else PRESETS[args.board]
        if (args.width is None) != (args.height is None):
            parser.error("Give both --width and --height, or neither.")
        if args.width is None:
            # Read-only: the camera's largest side-by-side mode, else the built-in default.
            from .devices import device_modes, stereo_size
            mode = stereo_size(device_modes(device) or []) if session is None else None
            args.width, args.height = ((mode["width"], mode["height"]) if mode
                                       else (CameraConfig.width, CameraConfig.height))
        camera = CameraConfig(device, args.width, args.height, args.fps, lens_model=args.model,
                              pixel_format=args.pixel_format or "MJPG")
        controller = (
            Controller(
                board,
                camera,
                session=session,
                replay=bool(args.replay),
                output=args.output,
                inspection_log=args.inspection_log,
                inspection_images=args.inspection_images,
                stream_only=args.stream_only,
                diagnostic_guide=args.diagnostic_guide,
                pixel_format=args.pixel_format,
            )
            if session
            else None
        )
        workspace = Workspace(
            board,
            camera,
            output=args.output,
            controller=controller,
        )
        url = f"http://127.0.0.1:{args.port}"
        print(f"Stereo calibration: {url}  (press Ctrl+C here to close it)", flush=True)
        if not args.no_browser:
            opener = threading.Timer(1.0, webbrowser.open, args=(url,))
            opener.daemon = True
            opener.start()
        try:
            uvicorn.run(
                create_app(workspace, args.port),
                host="127.0.0.1",
                port=args.port,
                log_level="warning",
            )
        finally:
            workspace.close()
        return

    session = Session(args.session)
    try:
        if args.command == "calibrate":
            session.accept_fit(fit_snapshot(session.training_snapshot()))
            report = session.validate()
            session.phase("done" if report["passed"] else "validating")
            print(f"Calibration frozen: {session.path / 'results' / session.candidate['id']}")
        elif args.command == "validate":
            if session.candidate is None:
                parser.error("Fit this session before validating it.")
            print(json.dumps(session.validate(), indent=2))
        elif args.command == "physical":
            from pathlib import Path

            from .calibration import Calibration
            from .physical import physical_report
            from .session import atomic_json

            if session.candidate is None:
                parser.error("Fit this session before measuring it.")
            reference_file = session.path / "physical_references.json"
            source = Path(args.references) if args.references else reference_file
            references = (
                json.loads(source.read_text()) if args.references or source.is_file() else []
            )
            report = physical_report(
                session.observations("validation"),
                Calibration.from_dict(session.candidate["model"]),
                session.board,
                references,
            )
            if args.references:
                atomic_json(reference_file, references)
            atomic_json(
                session.path / "results" / session.candidate["id"] / "physical_report.json", report
            )
            print(json.dumps(report, indent=2))
    finally:
        session.close()


if __name__ == "__main__":
    main()
