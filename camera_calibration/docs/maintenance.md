# Maintenance and troubleshooting

## Installation and supported environment

Clone `https://github.com/pairlab-usyd/camera_calibration.git`, enter the checkout,
and run `uv sync --locked --group dev`. Python 3.12 on Linux is the primary tested
environment. The app uses V4L2 for cameras and POSIX file locks; native Windows
capture is not implemented. The browser is a client of the local Python server;
no frontend build or Node.js runtime is needed to use the dashboard.

Keep `uv.lock` and the OpenCV pin together. Check model math, the recorded detector
fixtures, and fresh verification when upgrading OpenCV. Run the commands in
`AGENTS.md`; a low training residual alone is not an upgrade acceptance test.

## Moving a checkout

Stop the dashboard before moving its directory. Preserve `sessions/`, `output/`
and any external sessions: these are ignored by Git and will not arrive in a clone.
Move the entire checkout including its `.git` directory, then run:

```bash
uv sync --locked --group dev --reinstall
uv run stereo-calibrate gui --session /absolute/path/to/session --stream-only
```

Reinstallation refreshes editable paths and executable shebangs. Update any desktop
launcher or service that uses an absolute path. Relative default sessions are
resolved from the current working directory; `launch_gui.py` always starts from
its own project directory. A saved session preserves its original board,
model, resolution and measured dimensions after relocation.

On 2026-11-02 this workstation's checkout moved from
`/home/pairlab/Desktop/camera_caliberation/camera_calib_charuco` to
`/home/pairlab/Desktop/camera_calibration`. The redundant outer directory contained
a separate Git repository and README. They were moved into
`~/.local/state/camera_calibration/migration-20261102-202640/` before removing the
empty directory. The backup includes `parent.git`, `parent-README.md`, the prior
working diff and migration metadata. It is local recovery material, not a project
runtime dependency or part of the published repository.

## Camera and dashboard

- Start from the checkout: `uv run stereo-calibrate gui --no-browser`. Visit the
  printed `http://127.0.0.1:8765` address in a browser on the same machine.
- If another process already owns the camera, use the existing dashboard or close
  that process before starting live capture. To test without touching the camera,
  use `--replay /path/to/session --port 8766 --no-browser`.
- The camera selector lists all discovered image-capture inputs without filtering
  by the current selection. Click **Refresh** after plugging in a camera. Refresh
  preserves your selection and does not reconnect the active stream. Disconnected
  selections remain labelled **not detected**, rather than switching cameras.
  **Custom device path or index** accepts existing numeric indices or persistent
  `/dev/v4l/by-id/…` paths. Identical camera names are distinguished by device path.
- Discovery queries V4L2 capabilities without capturing frames. Metadata-only
  siblings are excluded; permission/busy errors remain visible instead of hiding
  the device. On the audited USB stereo rig, `/dev/video0` captures images and
  `/dev/video1` is metadata, so there is one usable camera input, not two.
- A resolution error means the camera did not deliver the requested full stereo
  frame size. Choose an advertised camera mode; the app deliberately does not
  resize calibration observations to make a mismatch disappear.
- **Stream only** leaves video running with detection and capture suspended.
  Resuming detection does not automatically resume capture.
- The launcher reuses an existing server at the selected port. The CLI exposes
  session, replay, model and camera settings; the launcher uses the defaults only
  when no server is already running. Its log is `output/gui-PORT.log`.
- A browser automation host connection failure does not imply an app failure.
  Check `/api/state` and open the printed URL manually. Visual automation and HTTP
  regression tests establish different things; record which was actually run.

## Files and reproducibility

Commit code, small regression fixtures, documentation and the reference board.
Do not commit virtual environments, captured sessions, generated reports or logs.
The packaged PDF and manifest are provenance records; their historical paths and
commands are intentionally preserved. Use the current README for commands.

Image-folder outputs are training fits. Session candidates additionally preserve
capture IDs, model, board, environment and independent check reports. A final pass
applies to observed locations, not hidden areas or a guaranteed millimetre accuracy.

## Automated checks

`.github/workflows/verify.yml` runs the locked Python checks, frontend regressions
and package build on Ubuntu/Python 3.12 for pushes and pull requests. Action commits
and uv are pinned; update them deliberately. The workflow follows the
[official uv GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/).
CI uses synthetic and committed image fixtures; it does not access a physical
camera or certify a new calibration session.

The splitter rejects input/output directory aliases and duplicate input stems.
With `--overwrite`, both output images are staged first and previous outputs are
restored if publication fails. Replacing a pair in two directories cannot be one
filesystem transaction: interruption or power loss during replacement can still
leave a mixed pair. Keep the original stereo images so pairs can be regenerated.

The camera selector uses a native `select` rather than browser-dependent
[`datalist` suggestions](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/datalist).
Discovery follows the Linux kernel's
[`VIDIOC_QUERYCAP` documentation](https://docs.kernel.org/userspace-api/media/v4l/vidioc-querycap.html):
when `V4L2_CAP_DEVICE_CAPS` is present, filter using the individual node's
`device_caps`, not the union of capabilities for the whole physical device.
