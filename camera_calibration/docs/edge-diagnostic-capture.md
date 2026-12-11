# Controlled edge captures

Use a frozen reprocessed candidate to distinguish repeatable regional error from
target-dependent localization and capture variability. These recordings do not
train the model or qualify it. The 3 November investigation reproduced seven
failed saved checks after the native detector and fisheye pose fixes; neither
reprocessing nor these diagnostics should be described as a proven edge repair.

## Prepare the session

Keep the relative camera mounting, focus, image mode and target identity unchanged.
If they changed, establish a new calibration baseline before comparing fresh images
with the old model. Stop any writer for the source session, then run:

```bash
uv run stereo-calibrate reprocess-session sessions/20261102_231714_262705 \
  --output sessions/20261102_231714_262705-reprocessed
```

The output must be a separate, new directory. Source files are never edited. The
command re-detects originals with the saved swap/board/model settings, preserves
all roles and exclusions, and applies the normal training-only outlier policy.
Unusable training stops the operation instead of dropping a view. Failed check
detections remain failed regression evidence. The original manifest, including
its candidate history, is archived at `provenance/source-session.json`; image and
implementation hashes are stored in the derived session's provenance. Original
result files remain in the source. The derived session has only the new candidate.

Preparation and checks run in a temporary directory. Publication reserves a new
output directory and writes its manifest last. An ordinary error removes the
incomplete output; a killed process may leave a temporary/incomplete directory
that must be inspected before choosing a different destination. Nothing silently
overwrites an existing directory. A new fit always starts with all nine fresh
regions pending.

## Compare MJPEG and uncompressed YUYV at one upper-left pose

The [root-cause report](edge-root-cause-20261103.md) found per-eye corner noise at the
upper-left that no model removed. MJPEG compression is a plausible, untested cause.
Test it before collecting new upper-left training views:

1. Stop any other program using the camera, including an open dashboard.
2. Rest the board on a rigid support near the upper-left of the left image (about
   x 150–420, y 80–280 in the 1280×720 left image), at your working distance.
   Do not move it until both recordings are finished.
3. Record about 15 seconds in each format. Recording starts immediately; press
   Ctrl+C to stop. Neither run writes training or verification captures.

```bash
uv run stereo-calibrate gui --session sessions/20261102_231714_262705-reprocessed \
  --inspection-log output/format-ab/mjpg --inspection-images \
  --pixel-format MJPG --no-browser --port 8766
uv run stereo-calibrate gui --session sessions/20261102_231714_262705-reprocessed \
  --inspection-log output/format-ab/yuyv --inspection-images \
  --pixel-format YUYV --fps 5 --no-browser --port 8766
uv run stereo-calibrate compare-recordings output/format-ab/mjpg output/format-ab/yuyv
```

The camera refuses to start if the device delivers a different format than
requested; frames are never mislabelled. `--pixel-format` overrides a saved
session's format only for these diagnostic recordings, and never edits the session.

Read the result only when `same_pose` is true. Compare `left_reprojection_rms_px`
and `right_reprojection_rms_px`, the per-eye corner noise against the frozen model;
the upper-left MJPEG hold measured about 0.46–0.53 px. A clear reduction with YUYV
means compression contributes: create the new calibration session with
**Stream format: YUYV** (or `--pixel-format YUYV --fps 5`). No reduction means lens
blur at that corner is the limit, and more views alone may not fix it.
`temporal_rms_px` includes slow board drift, so treat it as a stability check.

## Record five placements

### Guided edge repeat after the centre control

The centre control from the 19:16 recording passed. For the remaining four edge
holds, use the existing dashboard hint system:

```bash
uv run stereo-calibrate gui --session sessions/20261102_231714_262705-reprocessed \
  --diagnostic-guide --port 8766
```

Refresh the dashboard after upgrading the app. Press **Begin diagnostics**; until
then the camera preview runs but no diagnostic images accumulate. Follow the blue
target circle, white centre cross, movement illustration and existing hold bar.
The preview is locked to the original detected frame so the hints match its pixels.
The sequence is upper-left, upper-left rotated 90°, lower-right, lower-right rotated
90°. Targets and approximate size come from the most extreme measurable saved
check in each region; the metadata names those source captures.

Use a rigid support. Flat on the table is fine only if the requested location and
size are reachable. A distance hint may require a raised support. The first pose's
tilt is free; the rotated pose must preserve its centre, distance and plane.
Partial boards are accepted with at least 12 non-collinear shared corners.

The guide reuses the normal shared-corner stability check: three seconds settling,
then five seconds of stationary samples spaced at least half a second apart.
Movement, detection loss, stale timestamps or long frame gaps restart the hold.
All processed frames after Begin remain in the log, including transitions, failed
alignment and abandoned hold attempts. Accuracy residuals never gate progress.
Each completed hold lists its sampled frame IDs in a `diagnostic_pose_complete`
event. Those frames must have saved successfully before a hold advances. After all
four holds the log closes automatically; **Stop recording** ends an incomplete run.
A new run requires reopening with the same command and creates a new log directory.

These position/size/rotation tolerances guide the comparison; they do not qualify
the calibration or establish physical accuracy. The original source sessions,
candidate reports and training observations remain unchanged.

### Continuous recording without the guide

Close other camera owners. Start the derived session in diagnostic mode:

```bash
uv run stereo-calibrate gui --session sessions/20261102_231714_262705-reprocessed \
  --inspection-log --inspection-images --port 8765
```

The dashboard says **Diagnostics** and offers **Stop recording**. Automatic training,
fitting and verification capture are disabled for this run, even after recording
stops. Opening this mode does not revalidate or rewrite the candidate's reports.
The source frame is saved at the original side-by-side resolution, without preview
overlays or additional JPEG encoding. A PNG does not undo the camera's own MJPEG
compression. Measurements use full original-image detection, including partial
boards. Every processed frame is retained, including no-detection frames; camera
acquisition may be faster than the detector.

Use the same mounted board, resting on a support rather than moving in your hands.
Keep lighting and camera settings fixed. For each placement, allow about three
seconds to settle, note the displayed frame ID, then remain stationary long enough
to retain at least five frames spaced roughly half a second apart. Record the
placement and settled frame-ID interval in your notes; do not select only passing
frames. Keep the entire recorded interval for comparison.

| Placement | Target |
| --- | --- |
| Centre | Control at the working distance. |
| Upper left | Match saved capture `0dc10ab771c2`. |
| Upper left, rotated | Rotate the board 90° in its own plane, maintaining approximately the same image footprint and distance. |
| Lower right | Match `c3b8c5d722c9` or `4a99f9eec82d`, including the extreme edge. |
| Lower right, rotated | Rotate 90° in its own plane at approximately the same footprint and distance. |

In the original **left 1280×720 image**, the upper-left observed corners span about
`x=151–385, y=102–246`; lower-right corners span `x=937–1177, y=450–662`.
These are observed-corner footprints, not the outer paper boundary. Preview pixels
are scaled, so compare using the original-image points/frames. Keep reliable
corners visible in both eyes; partial boards remain valid with enough shared,
non-collinear observations. A board near the middle-right of the table does not
test the extreme lower-right failure.

Stop recording after the five placements to avoid unnecessary image accumulation.
The log folder is shown in the dashboard and defaults to
`SESSION/diagnostics/runs/TIMESTAMP/`. Preserve `readings.jsonl`, its `frames/`
directory and the placement notes together. The metadata records the frozen model,
whether that candidate had passed, and that recordings earn no verification credit.

## Evaluate and decide

Evaluate all selected settled frames against that same frozen model using original
coordinates and unchanged full-field thresholds. Retain failed/missing detections,
per-eye IDs, signed residuals and the complete source recordings. Compare temporal
variation within each placement, image-space residual patterns across rotations,
and which printed corner IDs carry the errors. Persistent image-region bias suggests
coverage/model investigation; errors changing with board rotation suggest target
or localization investigation; variable repeats suggest capture/detection effects.
None of these patterns alone uniquely proves a physical cause.

Keep these observations out of fitting. Any additional training must be a separate,
declared collection, followed by a new frozen candidate and fresh checks in all nine
regions. Preserve the existing native RMS, rectified median/P95 and stability limits;
do not crop, shrink the projection or filter failed validation corners to obtain a
pass. Physical depth accuracy needs separate measurements.
