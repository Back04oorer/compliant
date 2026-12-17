# Camera Calibration

A shared Python engine for **single-camera intrinsics** and **stereo camera-to-camera
extrinsics**, with a local dashboard for side-by-side stereo cameras. It supports
fisheye, standard pinhole (5 distortion coefficients), and an explicit advanced
rational pinhole model (8 coefficients).

A pinhole model describes how a lens projects light, with radial/tangential lens
correction added. It does **not** mean “one camera”: each camera in a stereo pair
has its own intrinsic matrix and distortion coefficients. Stereo extrinsics give
the rotation and translation between those cameras.

## TopCam on Legion · RealSense D435i

On Legion, run `tui` (or `./tui` from the parent repository) and select **6**.
The menu runs this project's RGB dashboard in the foreground with its own
`envs/topcam` environment. A local graphical session opens the page automatically.
Over SSH, forward port 8765 and open http://127.0.0.1:8765 in your browser.
Press Ctrl+C in the terminal to stop the server and return to the main menu.

To launch the dashboard directly, run the command below from the project directory.
The serial below is the lab TopCam's **SDK serial**. Keep the camera fixed and use
the packaged A4 ChArUco board (7 × 5, 38/30 mm, DICT_APRILTAG_25h9). Check both
100 mm print scales before mounting it flat.

```bash
~/.local/bin/uv run --locked --extra realsense stereo-calibrate realsense \
  --serial 947522072236 --output "$HOME/Brian/compliant/data/calibration/top_rgb"
```

The RGB dashboard uses the **whole 640 × 480 color frame** at 30 FPS in BGR8.
The separate `gui` command splits stereo frames even with `--model pinhole`.
Close other TopCam viewers first. Use `--no-browser` for a remote terminal.
Open http://127.0.0.1:8765 on Legion or forward the same loopback port via SSH.

1. Click **打开相机**, then **开始采集**. Start at normal working distance.
   Move the cross into each blue circle, bring the board closer, then lift
   the orange highlighted edge toward the camera. Hold still for each capture.
   The program fits the project's five-coefficient pinhole model on 14 raw PNGs.
2. Change the board's tilt or distance and click **开始验证**. Capture nine
   fresh views, then lay the board flat on the work surface and click
   **开始桌面检查**. Both the frozen fit and SDK intrinsics are evaluated on
   the same detected pixels. A failed pose stays in the report.
3. A pause keeps the current run in memory. Closing the camera or disconnecting
   for 45 seconds releases it. Opening again starts a new run. Ctrl+C stops
   the server. Under each unique `rgb-*` directory, `source.json` records the
   stream and board, `fit/intrinsics_pinhole.npz` holds the candidate and
   `comparison.json` records independent reprojection errors in pixels.

This mode accepts the lab D435i's zero SDK color distortion coefficients.
It rejects other distortion vectors to avoid assuming an inverse model can be
used as an OpenCV forward model. It never writes camera settings, applies a fit
to the robot, or measures depth accuracy, stereo extrinsics or hand–eye pose.

### Right-arm pen calibration

In menu 8, release the RGB preview and select **笔尖手眼标定** at the top right,
or visit http://127.0.0.1:8765/pen. Keep the existing right follower online.
The page reads measured joint angles from `/slave_right/joint_states_single`
through the system ROS 2 Jazzy Python. It neither starts drivers nor sends
commands. The repository's NERO URDF defines `base_link` and `flange_link`.

Click **开启实时画面** to see the pen while positioning it. The live view and
the magnified crop mark the same corner as the frozen reference. The reticle
stays at the saved pixel even if the pen obscures the corner. Keep the camera
and board fixed. Check contact on the physical board, as alignment in the
image alone cannot establish contact. Recording or undoing a touch updates
the target. A retake replaces the reference and may change the visible IDs.
The preview releases the camera for photos and reconnects afterwards. Hiding
the tab stops the preview. Reopen it with the same button.

1. Select a completed RGB run for the same D435i and board. Its fitted K and
   distortion vector stay together throughout the run. Hold a rigid pen with
   a fixed tip. Do not regrip it. Place the tip on one fixed reference point
   for at least six distinct orientations, varying the tilt about multiple axes.
   Lift off between approaches. Click **记录姿态** or press Space at each stop.
   Stay still until the page updates. Confirm the pivot fit with **确认 TCP**.
   If the RMS exceeds 2 mm or the maximum exceeds 4 mm, check for slippage
   and correct poor contacts. For a solvable fit, **接受当前误差，继续标定**
   lets you accept the extra uncertainty for this run. The page and the
   `tcp.accepted_warning` field in both JSON files retain the warning.
2. Secure the A4 sheet on an unyielding planar support. Tilt is fine. Touch the
   exposed printed surface, with no cover between the pen and the print. Clear
   the view and take a photo. The orange circle on the still image identifies
   the next corner. Record each gentle contact in order. Undo an accidental
   recording before confirming. Corrections stay in the session log.
3. Lock the fit. Clear the view for a fresh verification photo. Record the
   other set of corners. Clear the view again for a final displacement check.
   A full board gives 12 interleaved corners per set. Partial views use only
   observed IDs, with at least six non-collinear corners per set. A displaced
   board invalidates the run. Start over if the pen slips or you regrip it.

After a server restart, **恢复上次 … 个姿态** copies the latest unconfirmed
pivot samples into a new session. Use it only if the pen is still mounted
exactly as before. The page checks the source intrinsics, robot model and
gripper opening. Once you confirm the TCP, restarting requires a new run.

The tool solves the fixed-point constraint for the tip offset in the flange
frame. For each set separately it estimates the printed plane in camera space,
intersects undistorted rays with that plane and uses URDF forward kinematics to
locate the tip. The first set alone determines the rigid camera-to-base transform.
The second measures held-out 3D distances and signed XYZ residuals in mm. The
reported errors include contact repeatability, model and camera errors on
that plane. Other heights and absolute grasp accuracy require separate tests.

Each run has its own `data/calibration/top_pen/pen-*/` directory beside
`top_rgb/`. It retains the original PNGs, observations, joint readings, model
provenance and progress in `session.json`. A completed run adds `result.json`.
`T_base_camera_mm` maps the RGB optical frame into the right base frame in mm.
The compatibility fields `T_base_camera` and `T_camera_base` use metres.
Results are candidates only. Nothing is applied to the robot or the camera.

## Start the side-by-side stereo dashboard

The dashboard targets **Linux** (V4L2 capture and POSIX session locks). Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12+;
Node.js 22+ is only needed to run the frontend tests. Use a side-by-side stereo
camera for live capture, or image folders for offline fitting.

```bash
git clone https://github.com/pairlab-usyd/camera_calibration.git
cd camera_calibration
uv sync --locked --group dev
./launch_gui.py
```

`./launch_gui.py` runs the app in that terminal and opens `http://127.0.0.1:8765`
in your browser. **Press Ctrl+C in the terminal to close it**: open sessions are
saved and the camera is released. If the app is already running, the script asks
whether to stop that copy and start the current code (`--port` and `--no-browser`
are optional). `uv run stereo-calibrate gui` does the same with every option.

If another program holds the camera, the app names it (PID, user and command) with
a **Take over camera** button. After you confirm, it asks that program to close
(SIGTERM) and reconnects; whatever that program was doing stops with it. It never
forces a program that ignores the request, nor one owned by another user account.

Choose a new session, match the board and lens model, apply the camera settings, and start guided
capture. The camera must deliver the requested resolution. Keep focus, zoom and the
rig geometry fixed throughout collection and use.

Selecting a camera automatically fills **Full stereo width** and **Image height**
with the camera's **largest** side-by-side size, and lists every side-by-side size it
offers. The app's own startup stream (`gui` without `--width/--height` also opens the
largest) and the size another program last left the camera at are not used. **A
calibration applies only to the mode it was captured in**: a smaller mode of the same
camera can be a crop of the sensor with a narrower view (on the 5 November local camera,
2560×720 sees about 157° across per eye against 187° at 3840×1200), so its numbers cannot
be rescaled. Choose the mode the program that will use the calibration runs at; the form
warns when you choose a smaller mode than the largest, when an entered size is not a
side-by-side size the camera offers, or when it offers none.
A 2560×720 stereo frame means width 2560 and height 720 (1280×720 per eye). You can override the fields; refresh preserves your edits. If detection is
unavailable, enter a supported mode manually. Saved sessions retain their original
resolution.

**Opening a saved session** checks its mode against what the camera offers (read-only,
no stream started). A banner names the session's mode when the camera's largest is
bigger, because programs using that calibration must run the camera at the session's
mode, and reports an error when the camera does not offer the session's mode or format
at all.

**Stream format** defaults to MJPEG. Uncompressed YUYV avoids JPEG artefacts but is
slower (about 5 FPS at 2560×720 on the tested camera); the camera refuses to start
if it cannot deliver the selected format. Each session keeps its format. See the
[MJPEG/YUYV comparison](docs/edge-diagnostic-capture.md#compare-mjpeg-and-uncompressed-yuyv-at-one-upper-left-pose)
before choosing YUYV for calibration.

```bash
# A wide-angle stereo rig; width is the entire side-by-side frame.
uv run stereo-calibrate gui --camera 2 --model fisheye  # Largest stereo mode; or --width/--height.

# Resume paused, or review without changing any saved data.
uv run stereo-calibrate gui --session sessions/SESSION
uv run stereo-calibrate gui --replay sessions/SESSION --port 8766
```

In the compliant workspace, run the commands above from `camera_calibration/` after skipping the clone and directory change.
The Python package `stereo_calibration` and command `stereo-calibrate` retain their
names for compatibility.
See [maintenance and troubleshooting](docs/maintenance.md) for relocation and
camera/browser connection issues.

The dashboard supports live and exact detected-frame previews, per-eye corner IDs,
partial-board status, movement cues, automatic steady-pose capture, training/check
coverage, candidate history, NPZ/YAML downloads, and millimetre diagnostics. Live
video runs independently of detection. **Stream only** suspends detection and
capture while keeping video available; resuming detection keeps capture paused.

Training **starts with the board on the table** (stereo sessions): five resting
placements, "Board on the table (2 of 5)", on whatever surface you work on. The guide
assumes nothing about where that surface is in the view; it may not reach the image
centre, and rods, arms or a table edge may cover part of it (on the 5 November local rig
the lower half of the view is off the table). Lay the board flat anywhere on the surface
first, where you work most, then let go. Each later placement only has to be at least
half the board's own length (as it appears, so the same at any distance; partly hidden
boards count) from every earlier one: grey rings around the green numbered dots show
where not to put it. Spread toward the edges of the area you will work in. Only a board resting still is saved: the board as a whole must move less than
0.8 px for a second (a resting board's rigid motion measured 0.23 px typical, 0.42 px at
most, while single corners jitter up to 1.2 px; a board held in the air drifts more).
If the surface is too small for five spaced placements, **No room for more on this
surface** ends the step from three; the report says so. There is nothing to type and no
area to mark: the placements actually recorded select the surface, in 3D (its distance,
tilt and flatness), which a marked image area could not, and the report states the share
of the view they span rather than claiming the rest of the surface. On another surface or
in another room, start a new session and the new placements define that surface. (mrcal
notes that a calibration is accurate only where the board was observed; Zivid's infield
correction likewise has the board placed where the work happens, not an area selected.)
After the fit, a placement found off that surface (lifted,
or on something else) is excluded from it and named in the report. Why: close-up
views pin down each lens, but at working distance the disparity is small, so a
0.05° error in the angle between the cameras, which close views cannot separate from
focal length and baseline, becomes about 1% of depth. On the 4 November rig the
board measured 1.1% large on the table (66 cm) with close-range training only, and
0.55% with resting surface views added (held out per spot); the nine close-range checks
still passed. Single-camera calibration (intrinsics only) does not need these steps.

Training ends with four **far-corner** steps. Each needs at least six distinct views
whose pattern reaches beyond 55° from the optical axis in that image corner of **both**
cameras (at least six such corners per view); titles show progress, such as
"Far lower left corner · 2/6". Earlier training views count, and a far-corner view
also covers the neighbouring corner circle. Vary tilt or distance between views.
The 55° angle is measured with a provisional fit; when a session has none (just reopened,
or the last attempt failed), one starts automatically, once per set of training views.
Once a fit exists, each corner circle sits where the board centre is 65° off the left lens
axis, or at the usual 15% from the image corner if that is nearer the centre. On a very
wide lens (the 5 November local camera at 1920×1200 per eye shows its whole ~187° image
circle) the 15% circles lay 70° to past 90° off-axis. OpenCV's fisheye model only covers
directions in front of the camera, so a view whose corners reach about 90° cannot be
conditioned: the fit sets it aside (both eyes), names it in the diagnostics and the guide,
and does not count it toward a corner. At most a quarter of the views may be set aside;
beyond that the fit fails as before.

A fisheye model must be fold-free (its image radius always growing with the off-axis angle)
only as far as the training data reaches, plus 5°: beyond that the 4-term polynomial is
unmeasured extrapolation. Early in a session on that camera the corners reached only
54–61° and the curve bent back at 84.5°, so every provisional fit was rejected and none of
the angle-based steps could proceed. Each model records and exports this per-eye
`qualified_deg`; models saved before keep the 90° rule. Undistorted coordinates beyond it
are not trustworthy. A data point beyond a fold still rejects the fit. A training request
created only because a fit failed is closed (and recorded) once a provisional fit succeeds.
Corrective movement cues (tilt, distance, roll) are held for 1.5 s within a step, so hand
tremor around a threshold does not flip the cue and restart its animation.
The nine verification circles are fixed fractions of the image. When a candidate is frozen,
any circle more than 65° off its left lens axis moves inward along its own direction to
65° and is stored with the candidate (`region_targets`). On that camera, whose lens centre
sits about 75 px left of and above the image centre, the lower-right circle lay 85° off-axis.
Candidates frozen before keep their original circles. A training view whose corners the
fitted model cannot undistort is also set aside and the fit repeated (same quarter limit);
the offline single-camera fit sets aside ill-conditioned views and records `qualified_deg`
the same way.

**Blur check.** Every frame measures how precisely each corner is located: its
position is refined with several window sizes, and blur (motion, focus, soft image
edges) makes the result depend on the window. If the typical corner in either
camera is uncertain by more than 1 px, the hold bar does not start and the guide
asks you to hold still or move the board a little closer; the final
full-resolution check applies the same limit, so nothing blurred is saved. Among
the steady frames of a hold, the one with the most precise corners is kept.

**Work-surface checks.** New calibrations also require two fresh checks lying on
the surface, at circles on the diagonals between your resting placements. Each must lie on
the surface measured during training (within 3% of its distance, at least 15 mm);
otherwise it is a placement failure and is simply recaptured. The results report the
surface distance and tilt, the board's size error on the surface with its depth
equivalent, and the smallest square size seen there. Above ±1% it warns (a bent
board, a wrong square size, or resting views that missed part of the area); it is not
a pass/fail rule. On the 4 November rig about +0.55% (≈3.6 mm at 66 cm) remained
after surface training: 3 to 8 resting views changed it by under 0.1%, and dropping
close views did not help, so that residue is a limit of this lens and lens model. Below 20 px per square the app recommends a board with larger squares.
Sessions trained before these steps keep their own nine-region result.

**Board-size check.** Pixel checks cannot see a change of scale. Verification
therefore compares the board's reconstructed size in the current checks with the
training views at the same distance. A difference above 0.5% (with at least five
checks) shows a warning: the board or the camera changed after training, and
millimetre measurements will carry that error. It does not change pass/fail. With
the A4 board one view measures size to about ±0.5% and nine checks to about ±0.2%.

The workflow decides when training is enough; there is no extra-views button:

- **Stable fit.** After fitting, every view is left out once. Training is complete only
  if no single view moves the cameras' mapping, or any far corner's stereo alignment,
  by more than 0.5 px. An unstable corner automatically gets three new views.
- **Failed checks.** A failed check is recaptured once automatically. A second
  calibration failure in the same area adds three new training views there and refits
  (every refit needs nine fresh checks). Placement or detection problems only ask for
  a recapture.
- **No loops.** At most two training rounds per area and three for stability. If the
  limit is reached, capture stops with a report ("Calibration stopped") rather than
  retrying; the fit, checks and history are kept.

The blue circle marks where the **printed pattern centre** belongs in the left
image. Move the white cross inside it; the board need not fit inside the circle.
Tilting is allowed at edges. Dedicated tilt goals use the animated printed edge
instead of a position circle. Automatic capture uses the same circular tolerance
as the overlay: radius 10% of the shorter sensor dimension.

Collection adapts to measured weaknesses. After coverage, the system tests how
much each training view influences the two intrinsics, the stereo alignment and
each far corner's alignment. It requests supporting regions, tilts or corner
views automatically, then refits. A failed fresh check shows the failed image,
measured error and recapture instruction; the rounds and their limits are listed
below. Failed evidence remains visible. Approximate readiness and a minimum
remaining capture count update as evidence arrives; this is not a promised time
or fixed total. See the [adaptive calibration design](docs/adaptive-calibration.md).

Tilt guidance highlights only the requested printed edge in both detected camera
images. The main illustration moves the board toward the requested pose while its
edge gradually changes from red to green, then fades before resetting. This loop
demonstrates the movement; the capture hold bar reports actual steadiness. Pausing
freezes the animation, and reduced-motion settings show a static target. Diagnostic
holds retain their current/target comparison.

In the measured camera image, red marks the current edge and solid green means
ready to hold. With a fitted model, left/right turns also show a faint projected
green edge and arrow demonstrating which way to turn. Top/bottom turns have no
extra camera-view turn cue. These drawings never modify saved images or points.
Closer/farther cues animate board size and outline all four edges; position cues
move toward the blue circle. Dedicated tilt steps allow any position with enough
corners visible in both cameras.
Use **Detected frame · Original** for attached edge highlights; faster live video
never borrows an older detection's edge positions.

During fitting, a separate calculation bar shows left/right camera fitting, stereo
alignment, completed stability refits and elapsed time. Its percentage measures
finished work, separately from overall calibration readiness.
The prominent **Capture hold** bar shows zero while waiting for steadiness and
resets when movement or frame timing invalidates the hold. Results distinguish
camera geometry from full-field rectification; both must pass the existing budgets.
See the [edge-review and physical-cause investigation](docs/bug-report-local-edge-review-20261103.md)
for the recorded failures, tested fix, and remaining physical measurements.
The [completed guided edge holds](docs/guided-edge-findings-20261103.md) document
the latest frozen-calibration failure and the training-only refinement experiment.
The [edge root-cause report](docs/edge-root-cause-20261103.md) rules out the board and
synchronization, and explains the joint stereo refinement now used by every fit.

### Stereo alignment check

Each fresh check requires a full-field vertical epipolar median below 0.5 px and
95th percentile below 2 px. New fits measure it as elevation angles about the baseline
at the central rectified pixel scale (equal-angle rectification, as
[mrcal recommends for wide lenses](https://mrcal.secretsauce.net/stereo.html)). It matches
perspective rectification at the image centre but is not magnified toward the edges,
where perspective rectification of this ~160° lens inflated errors by 1.3–1.7×.
Calibrations fitted before this change keep the perspective check they passed under
(`verification_policy` in each candidate). See the
[edge root-cause report](docs/edge-root-cause-20261103.md#pass-fail-check-and-the-upper-left).

## Reference board

New sessions use the exact supplied PDF, packaged at:

[`stereo_calibration/data/a4-7x5-38/stereo-charuco-7x5-38-a4-v1_A4.pdf`](stereo_calibration/data/a4-7x5-38/stereo-charuco-7x5-38-a4-v1_A4.pdf)

| Property | Value |
| --- | --- |
| Squares | 7 columns × 5 rows |
| Square / marker side | 38 / 30 mm nominal |
| Dictionary / layout | `DICT_APRILTAG_25h9` / modern |
| Inner corners / marker IDs | 24 / 0–16 |
| Printed pattern / paper | 266 × 190 mm / A4 landscape |

This is a suitable target for close-range calibration, including partial views.
Print at **100% / Actual size** and mount it flat on rigid backing. The sheet
carries its own checks:

| Mark | Should measure | Confirms |
| --- | --- | --- |
| Vertical and horizontal bars (mm ticks) | 100.0 mm each | printer scale in both directions |
| Top ticks (square edges), first to last | 266.0 mm | horizontal scale over the whole pattern |
| Right ticks (square edges), top to bottom | 190.0 mm | vertical scale over the whole pattern |
| Diagonals between the corner squares' outer corners | 326.9 mm, equal | no skew |

Within ±0.3 mm on the tick spans the print is accurate to about 0.1%; the shorter
bars alone give about ±0.5%. Measure after mounting. The file itself is audited
exactly: page 297 × 210 mm, every rectangle on the OpenCV board geometry, bars
100.000 mm, ticks every 38.000 mm. The archived print record reports a 100 mm
ruler check but no rigid mounting; it does not establish current flatness or
physical accuracy. The UI separates nominal print dimensions from the measured
square length used for calibration. It scales marker length by the same ratio.
Do not apply one uniform scale correction to a visibly stretched or warped print.

The older `existing-20mm` (11×8) and `a4-30mm` (8×6) presets remain available.
Existing sessions retain their original board and resolution; they are never
silently changed to the new default. Import a custom BoardConfig or board manifest
JSON in the UI, or pass `--board-json /path/to/board.json`. Custom marker IDs are
supported. The copied source manifest is provenance; use the commands in this
README rather than historical command examples embedded in that manifest.

```bash
uv run stereo-calibrate board --preset a4-38mm --output output/pdf/board.pdf
```

Every sheet is generated from canonical OpenCV geometry by the layout that
produced the reference sheet (ported from Auto Grasp's
`scripts/setup/charuco_board.py`): both 100 mm bars, square-edge ticks and print
notes. The default sheet is regenerated byte for byte and refused unless it matches
the SHA-256 in its manifest; the packaged PDF remains the recorded reference.
`boards.verify_pdf` checks any sheet against its board.

## A support rod can block the view

The full board need not be visible. At least **12 shared, non-collinear ChArUco
corners** must remain for a stereo capture/check. Each camera may see additional,
different corners; all retained points are used in the stereo fit. Hidden corners
are never invented. Move or tilt the board around the rod while keeping the rig
fixed. If too few corners remain, use a closer view or a larger target. Image
locations hidden by a fixed rod cannot be verified; coverage counts show only
observed corner locations.

## Offline intrinsics and stereo fitting

A single-camera image folder is enough to fit intrinsics. Pick the lens model
explicitly, and collect varied positions, distances and moderate tilts at one
resolution. Three poses are only a numerical minimum, not an accuracy guarantee.

```bash
uv run stereo-calibrate intrinsics --images /path/to/mono \
  --model pinhole --board a4-38mm --output output/mono

# Paired folders must contain matching, unique filename stems.
uv run stereo-calibrate stereo --left-images /path/to/left --right-images /path/to/right \
  --model fisheye --board a4-38mm --output output/stereo

# Optional independently calibrated, model-tagged intrinsics are kept fixed.
uv run stereo-calibrate stereo --left-images /path/to/left --right-images /path/to/right \
  --left-params output/left/intrinsics_fisheye.npz \
  --right-params output/right/intrinsics_fisheye.npz \
  --model fisheye --output output/stereo

# Refit cached observations, then evaluate saved checks.
uv run stereo-calibrate calibrate sessions/SESSION
uv run stereo-calibrate validate sessions/SESSION

# After a detector update, re-detect original images into a NEW session.
uv run stereo-calibrate reprocess-session sessions/SESSION \
  --output sessions/SESSION-reprocessed
```

Reprocessing leaves the source session and its results untouched. It copies original
images without re-encoding, preserves the board, lens model, camera order, capture
roles and exclusions, and fits the re-detected training observations. All saved
checks are evaluated again as historical evidence, including failed detections.
The derived session contains one new candidate and an exact source manifest under
`provenance/`; it starts with zero fresh verification credit. Existing destinations,
active source writers and invalid/missing images are rejected. Version 1/2 sources
must first be explicitly upgraded with the command below.

Offline fit reports are training diagnostics, not independent verification. Use
the dashboard to collect fresh checks against a frozen candidate. New candidates
require fresh checks in all nine guided regions; older checks remain regression
evidence. The latest attempt per region qualifies the current candidate; every
failed and replaced attempt stays visible in history. Existing version 1/2
sessions require a one-time upgrade before opening:

```bash
uv run stereo-calibrate upgrade-session /path/to/SESSION
# Optional explicit exclusion of an unintended training target:
uv run stereo-calibrate upgrade-session /path/to/SESSION \
  --exclude-training CAPTURE_ID --reason 'Unintended target'
```

The upgrader backs up the complete session beside the original, preserves images
and old results, and refits retained training into a new candidate. New evidence
is still required before that candidate can pass.

To investigate a frozen candidate before it passes verification:

```bash
uv run stereo-calibrate gui --session sessions/SESSION-reprocessed \
  --inspection-log --inspection-images
```

This records original PNGs and frame-matched measurements without changing the
candidate, adding training or earning verification credit. It uses the full
detector, so recording rate depends on detection speed. **Stop recording** ends
the log; reopen without the inspection flags to resume guided calibration.
Failed and zero-corner frames remain in the log. See the
[controlled edge-capture procedure](docs/edge-diagnostic-capture.md) for the five
placements needed to investigate the remaining edge mismatch.

For a guided repeat of the two edge positions and their 90° rotations, reuse the
dashboard's movement hints and hold bar:

```bash
uv run stereo-calibrate gui --session sessions/SESSION-reprocessed --diagnostic-guide
```

This requires saved measurable upper-left and lower-right checks to define the
targets. Press **Begin diagnostics** when ready. The guide records all processed
frames, including failed alignment and transitions, labels each pose/attempt, and
automatically stops after four supported holds. Each hold settles for three seconds
and collects spaced frames for five seconds. No images accumulate before Begin.
Rotation checks preserve the first hold's centre, distance and tilt. A flat table
is suitable when the target position and apparent size can be reached; otherwise
follow the distance hint and use a rigid support. No training or verification credit
is awarded.

Legacy `calib_charuco.py` and `stereo_calib.py` paths now delegate to these shared
commands. Their options are shown by `--help`; obsolete automatic “latest file”
selection, model guessing and duplicate solvers were removed.

```bash
# Optional manual lossless capture, splitting, and correction-only viewers.
uv run python -m stereo_calibration.capture --board a4-38mm
uv run python -m stereo_calibration.image_io --input stereo_images
uv run python -m stereo_calibration.viewer --params output/stereo/stereo_params.npz
uv run python -m stereo_calibration.viewer --mono --params output/mono/intrinsics_pinhole.npz
```

## Results and accuracy

Each candidate exports `stereo_params.npz`, `stereo_params.yaml`, per-eye NPZs,
`candidate.json`, `report.json`, and, after evaluation, `physical_report.json`.
Image size and model are explicit. Translation units are **millimetres** and the
transform convention is:

```text
X_right = R * X_left + T
```

These are camera-to-camera extrinsics. Robot/world registration is outside this
project. Old recorded data is preserved, including data from removed robot-specific
code. Untagged external NPZ files require an explicit `--model`; distortion-vector
length alone does not identify a lens model.

The guided target is <1 px RMS for training, per-camera fresh reprojection, and
bidirectional inter-camera fresh reprojection in original sensor pixels. Final
fits also require leave-one-view-out P95 mapping changes ≤0.5 px, and each fresh
check requires canonical full-field rectified vertical median <0.5 px and P95
<2 px. Visible-viewport gaps are shown separately and cannot hide full-field
failures. A pass establishes measured stability and geometric
consistency on the recorded observations, **not absolute depth accuracy**.
Millimetre reports add triangulated board-length residuals, plane residuals and
repeated-length variability. Board dimensions used for fitting are not independent
physical ground truth.

Optionally provide independently measured lengths and their uncertainty:

```json
[
  {"capture_id":"SAVED_VALIDATION_CAPTURE_ID", "corner_ids":[0,5],
   "length_mm":190.1, "uncertainty_mm":0.2,
   "source":"Independent caliper measurement across these corners"}
]
```

```bash
uv run stereo-calibrate physical sessions/SESSION --references /path/to/references.json
```

References are stored separately in the session and reused for subsequent reports.
Reported uncertainty belongs to the reference measurement; it does not estimate
camera reconstruction uncertainty or establish a global accuracy specification.

## Development and audit

Read [AGENTS.md](AGENTS.md), [architecture](docs/design.md), and the
[2026-11-02 audit](docs/audit-20261102.md). OpenCV contrib is pinned to the tested
5.0.0 wheel; numerical adapters account for its Python API/point-shape changes.

```bash
uv run pytest
node --test tests/*.mjs
uv run ruff check stereo_calibration tests scripts launch_gui.py
uv run python scripts/benchmark_detection.py /path/to/board-stereo.jpg --stereo --repeats 20
```

The [recorded detection benchmark](docs/benchmark-20261102.json) reduced median
full-board detection time from 84.2 to 12.3 ms on the saved 1600×500 pair with
identical corners. Partial boards retain exhaustive recovery; this is not a promise
of the same speedup on occluded images, different hardware or full camera latency.
