# Architecture and calibration decisions

## Boundaries

| Modules | Responsibility |
| --- | --- |
| `config`, `boards` | Immutable configuration, canonical geometry, verified PDF and custom targets |
| `detection`, `observations` | Current-image evidence, corner IDs, full-resolution OpenCV refinement and capture eligibility |
| `lenses`, `poses`, `opencv` | Explicit model dispatch, numerical guards and OpenCV version adaptations |
| `intrinsics`, `calibration`, `joint` | Training-only filtering, per-eye intrinsic seeds, stereo registration and joint stereo bundle adjustment |
| `artifacts`, `offline` | Tagged serialization and shared image-folder workflows |
| `validation`, `verification`, `readiness`, `physical` | Frozen-model pixel checks, fresh final coverage, stability and bounded automatic rounds, triangulation and reference comparisons |
| `format_comparison` | Read-only comparison of two diagnostic recordings (e.g. MJPEG versus YUYV) |
| `guidance` | Pose, movement targets, hold stability and duplicate suppression |
| `session` | Writer lock, atomic persistence, capture roles and immutable candidate history |
| `camera`, `controller`, `workspace` | Latest-frame acquisition, single-writer workflow, session switching and camera ownership |
| `preview`, `live_preview`, `inspection` | Display-only rendering, frame-matched overlays and live diagnostics |
| `schemas`, `web`, `static/` | HTTP contracts, loopback service, setup, navigation, video and feedback |
| `capture`, `image_io`, `viewer` | Optional manual tools using the same configuration and lens operations |

Legacy scripts contain only entry-point adapters. `marker_preview` and
`viewer_geometry` preserve small historical helper interfaces; calibration uses
ChArUco chessboard corners, not hand-built marker coordinates. The browser has no
numerical calibration code. Its setup, session navigation, video, inspection and
movement rendering live in separate JavaScript modules.

## Data and concurrency

The camera reader replaces its latest frame rather than queuing stale frames.
The controller owns workflow changes through a command queue. Fitting runs in a
spawned worker on a training-only snapshot; stale training IDs or a mismatched
model prevent acceptance. Each eye has a separate detector for concurrent work.
The OpenCV thread default is retained after local measurement. Fitting snapshots
scope BLAS to one thread via `threadpoolctl` and restore the prior setting afterwards;
this runs in the separate GUI fitting process, so detection remains independent.
A spawn-initialized queue reports fitting stages and completed stability checks;
job IDs prevent delayed messages from an old fit updating the next fit's bar.

Raw previews do not compute rectification. Rectified previews are generated on
request at display resolution, with cached maps and pixel-centre-correct projection
scaling. Four bounded measurement records retain original frames for lazy rendering.
Native observations, saved PNGs and fitted matrices are never resized. Live frames
have independent sequence IDs and never borrow corner overlays from older images.
Camera discovery reads the current full-frame size with V4L2 `VIDIOC_G_FMT`
(single/multi-planar) and the offered discrete sizes with `VIDIOC_ENUM_FMT` and
`VIDIOC_ENUM_FRAMESIZES`, using native structure alignment and read-only descriptors.
It never starts a stream or sets a format. The current size is whatever the last
program left, so new-session selection fills the camera's largest side-by-side size
instead (each eye between square and 2:1). A calibration is valid only at the mode it
was captured in, and a smaller mode can be a narrower sensor crop, so no fixed size is
preferred and this app's own running stream does not override the camera's largest;
choosing a smaller one is explained in the form. Without a size list, the active or
current size is used. Opening a saved live session compares its mode with the offered
sizes and formats (`devices.check_mode`) and shows a warning or an error. Manual overrides survive refresh, a
non-stereo entry is flagged, and saved-session dimensions are fixed.
The API follows the Linux [format negotiation](https://docs.kernel.org/userspace-api/media/v4l/vidioc-g-fmt.html)
and [frame size enumeration](https://docs.kernel.org/userspace-api/media/v4l/vidioc-enum-framesizes.html) documentation.
When the camera is busy, the workspace lists the other processes holding the device
node (read from `/proc/<pid>/fd`, never signalled to find out). Taking over requires
the user to confirm that exact list; the workspace refuses if a new holder appeared
or one belongs to another account, sends SIGTERM, waits up to 5 s for the device to
be released, then reconnects. It never escalates to SIGKILL.
The local ABI was checked against the system V4L2 C header, and read-only probing
reported 3840×1200 on the currently connected camera.

The server binds to loopback and checks Host/Origin. Sessions have a filesystem
writer lock. Original images precede manifest references; JSON writes use temporary
files, fsync and atomic replacement. Undo excludes a capture without deleting its
image. Replay is read-only. Runtime manifests are version 3. The explicit
`upgrade-session` conversion backs up version 1/2 sessions, retains their board
and lens identity, and creates new fits without rewriting historical candidates.

## Numerical and verification policy

`BoardConfig.create()` caches canonical OpenCV geometry. No module mutates cached
boards. The board identity includes dictionary, layout, marker IDs, dimensions and
physical lengths. The shipped PDF is verified by its manifest hash; print dimensions
and measured calibration scale are separate concepts.

Intrinsics use the selected fisheye, pinhole-5 or advanced rational-8 model. New
stereo fits use OpenCV 5 `registerCameras` with fixed intrinsics and independent
object/image arrays for the two eyes. All retained corners enter eligible stereo
pairs; points are not discarded to impose an equal count. We require at least 12
shared non-collinear corners as a conservative capture/validation policy, even
though the solver itself permits distinct visibility sets.

Validation does not filter corners. It evaluates per-camera and bidirectional
cross-camera reprojection in native pixels. Canonical full-field rectified vertical
error also gates acceptance. Reconstructing the canonical projection from the
calibration makes that gate independent of preview zoom; the in-viewport subset
is displayed separately. Invalid IDs, out-of-image/non-finite
coordinates, nonpositive depth, inverse-distortion failures, improper rotations and
folding radial mappings cannot silently pass. The fisheye monotonicity check covers
the forward hemisphere; pinhole/rational checks cover radii needed by sensor corners.
These numerical guards do not establish accuracy in unsampled image regions.

Each new final candidate needs fresh passing observations in all nine guided
regions. Prior checks are re-evaluated as regression evidence. They do not satisfy
a new final round. The latest current-candidate attempt qualifies each region;
replaced and failed attempts remain visible. Old candidates retain the policy
recorded when created. Final fits must pass an influence diagnostic, and repeated
numeric geometry failures automatically request targeted new training. Repeated
rectification-only failures under a stable fit pause for explicit review, preserving
the candidate and fresh regional passes; retry and targeted training are separate
choices. Additive geometry/rectification status fields describe both quality checks
without changing the version-3 acceptance policy. See
[adaptive calibration](adaptive-calibration.md) for the stopping rule, research
basis, progress estimate and unlimited retry policy. A provisional fit may guide collection but is not a final
qualification. Coverage is a count of observed corner locations, not a mask proving
that every pixel was tested. Support rods can leave permanently unverified areas.

Millimetre diagnostics triangulate only shared observed corners, reject invalid
homogeneous/depth solutions, and report all pairwise board lengths, plane residuals
and repeated-length variability. Independent reference lengths carry their source
and uncertainty. Since the board itself defines scale, board consistency cannot
prove absolute depth accuracy. No blanket physical-accuracy pass is emitted.

## Official sources and adopted practices

Researched against the current official OpenCV 5 documentation on 2026-11-02:

- [ChArUco detection](https://docs.opencv.org/5.0/tutorials/objdetect/charuco_detection/charuco_detection.html): partial visibility, canonical board geometry, local-homography interpolation and the caution against marker-corner subpixel refinement near chessboard corners. Marker refinement is disabled in the calibration detector; ChArUco corners receive bounded, native-image refinement. The reference board's white gap is 0.933 marker modules, above the documented 0.7-module guidance.
- [Camera calibration and registerCameras](https://docs.opencv.org/5.0/main_modules/calib.html): independent per-eye point sets and fixed-intrinsic registration. Its float32 object/image input sets a small numerical precision floor, accounted for in synthetic tests.
- [Projection and undistortion](https://docs.opencv.org/5.0/main_modules/d_projection.html): model-consistent projection, inverse distortion and radial monotonicity. OpenCV 5 accepts iterative termination criteria directly on `undistortPoints`; the old `undistortPointsIter` Python name is absent in the tested wheel.
- [Fisheye calibration](https://docs.opencv.org/5.0/main_modules/calib3d_fisheye.html): dedicated fisheye intrinsics/projection and fixed skew. The compatibility adapter uses the point shape accepted by the pinned wheel.
- [Interactive calibration](https://docs.opencv.org/5.0/tutorials/calib3d/interactive_calibration/interactive_calibration.html): stable automatic captures, diverse coverage and avoidance of ill-conditioned extreme poses. Exact thresholds and the fresh-final policy above are application decisions, not claims that OpenCV mandates them.

## Testing and maintenance

Known-geometry tests cover fisheye, pinhole and rational models, variable visibility,
transforms, export/import, invalid inputs and independent checks. Rendered board and
recorded fixtures cover detection/refinement. Session/workspace tests cover data
preservation and lifecycle behavior. Frontend tests exercise board identity,
obstruction feedback, movement rendering and application initialization/submission.
Use the benchmark script for detector changes and retain both latency and coordinate
comparisons. See the audit for measured results and remaining hardware limitations.

## Guidance and calculation audit (2026-11-03)

Grid-position animation remains unchanged. Tilt/distance illustrations compare a
red start with a fixed green target and a directional arrow. Tilt highlights one
printed edge; distance highlights all four. The detected Original preview follows
the actual printed edge independently in each camera, including when the board is
rolled/upside down. Sampled edge projection follows lens curvature; homography is
an initial fallback. Projection failure hides that drawing. Drawings never modify
saved frames, observations or capture/acceptance conditions. High-rate live video
and rectified views do not borrow unmatched edge overlays.

The calculation review checked training/verification separation, all-view stability
resampling, numerical failure handling, native pixel units, partial/unequal corner
sets and worker lifecycle. No new numerical regression was found on the checked
recorded/synthetic cases. It did identify unnecessary BLAS thread overhead. We use
[threadpoolctl's scoped BLAS limits](https://github.com/joblib/threadpoolctl) for
synchronous fitting in the process worker; this controls underlying linear-algebra
threads separately from OpenCV's detector parallelism.

In one three-run comparison, the recorded 12-view full fit plus stability check had
median/max wall times **1.43/1.45 s → 0.80/0.82 s**. A 20-view synthetic case had
**40.48/52.41 s → 1.74/1.74 s**. Baseline times varied substantially across separate
rounds, so these are local measurements, not promised speedups. Removed corner IDs
and readiness decisions were identical. Maximum recorded parameter change was
7.4e-13; synthetic parameter changes were below 4e-8. See
[full benchmark data](calculation-benchmark-20261103.json). Solvers, iteration limits,
corner filtering and error budgets are unchanged.

Calculation progress counts one base fit plus each completed omitted-view fit;
within the base fit it reports left intrinsics, right intrinsics and stereo
extrinsics. A long individual solver stage holds its percentage while elapsed time
continues. Only the completed calculation reports 100%; that does not mean the
calibration passed. No fake timer or wall-clock ETA drives the percentage.

Validation: 114 Python tests plus two subtests, 13 frontend checks, Ruff, and Chrome
checks of all four tilt directions, closer/farther, ready state and calculation
progress. Camera screenshots use exact recorded frames and matched observations;
UI state fixtures exercise those stages without opening the physical camera.

The edge overlay's recorded-frame render benchmark (20 interleaved runs, including
JPEG encoding) measured 2.66 ms median before and 3.19 ms after.
This is a presentation cost; detection and capture evidence are unchanged.
