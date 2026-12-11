# Native corner refinement audit, 3 November 2026

Follow-up: [remaining edge diagnosis](remaining-edge-diagnosis-20261103.md) finds
another failure in the extra native refinement pass, quantifies perspective
magnification, and records why replacement experiments were not promoted. The
custom warped-patch correction below remains valid; it does not settle the edges.

## Confirmed defect and correction

The unconditional custom board-axis patch refinement biases small, blurred
ChArUco targets. This is a demonstrated software defect, independently of a
stereo model, target flatness, or an acceptance threshold. It supersedes the
earlier statement that no detector defect had been established. It does not
explain every remaining historical edge failure.

An OpenCV-rendered 7×5 board, known projective transform, fourfold supersampling,
Gaussian blur of 1.3 native pixels and reduced contrast reproduces the problem.
At approximately 20 pixels per square, the same 14 detected IDs have **0.081 px
true-coordinate RMS** after native OpenCV refinement and **0.658 px** after the
custom postpass. Even exact ground-truth inputs are displaced by the postpass:
0.625 px RMS across all 24 corners. Half-pixel source boundaries and downsampling
centres are accounted for. A separate review reproduced these results; the new
blurred tests fail the archived implementation in all three tested orientations.

The custom step uses a resampled patch with 64 samples per square. Its window
has only about 1.56 native pixels of half-width at a 20-pixel square. Resampling
supplies no additional independent sensor evidence. Existing tests used sharper
images or a difficult individual corner and missed this small, blurred-target
failure. The isolated roles of blur, marker bleed and resampling are not uniquely
identified; the unconditional replacement is the demonstrated error.

Production now keeps OpenCV `CharucoDetector` and the existing multiscale marker
search, followed by native `cornerSubPix`. The custom warped-patch module is
removed. Native refinement first uses a 3-pixel half-window. Only unchanged or
numerically unchanged seeds receive a bounded 7→3 recovery; total displacement
remains at most 5 native pixels. The near-stall tolerance is 0.0001 px, a numerical
trigger, not an accuracy threshold. OpenCV can return the original seed when
its proposed update exceeds the window. Two recorded junctions independently
support wider recovery; nine perturbed seeds converge to the same visible
junction in each. An unchanged seed can also be correct, so this is limited
recovery rather than evidence that every unchanged point is wrong.

OpenCV already supplies the calibration and corner algorithms. The previous
custom postpass generalized too broadly from special skewed-corner cases. See
the [official ChArUco workflow](https://docs.opencv.org/4.13.0/df/d4a/tutorial_charuco_detection.html)
and [native refinement source](https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/cornersubpix.cpp).

## Original-image comparison

All 92 original remote PNGs were copied read-only. Both detector versions were
run on exactly the active candidate's 76 training captures, its 16 other saved
captures, and 20 additional supported-table observations. All 76 training views
remain usable. The fitting recipe and training-only outlier policy are identical;
no validation points were removed or fitted. Every one of the 224 per-eye
corner-ID sets is unchanged.

| Measurement | Archived detector | Corrected detector |
| --- | ---: | ---: |
| Training RMS, left / right / stereo | 0.271 / 0.254 / 0.335 px | 0.261 / 0.212 / 0.297 px |
| Saved per-view checks passed | 10 / 16 | 10 / 16 |
| Supported-table checks passed | 2 / 20 | 19 / 20 |
| Stereo detection median / P95 latency | 34.9 / 209.5 ms | 13.4 / 165.2 ms |

Timing covers three warmed sequential passes through the same 112 decoded stereo
images locally, excluding image loading. It is not a live FPS guarantee. The
archived detector reproduces the saved active fit numerically. The supported
sets include three six-frame placements, so these are 20 observations, not 20
independent physical placements.

The remaining supported failure has rectified median 0.518 px against the
unchanged 0.5 px limit; native checks pass. Historical lower-right captures still
fail: `c3b8c5d722c9` P95 3.994 px and `4a99f9eec82d` 7.568 px. The latter's native
localization improves but its rectified score worsens. Removing the postpass does
not fix all edge alignment.

These are retrospective comparisons. Diagnostic models are not promoted session
candidates. Old observations/results remain unchanged; using corrected detection
requires re-detection in a separate dataset or new captures, a new fit, and fresh
verification in all nine guided regions.

## Physical sampling

Table-view squares measure approximately 20–26 native pixels, with compressed
directions near 17–18 pixels. AprilTag modules are commonly only 2–3 pixels wide;
marker margins can be about 2 pixels. Typical training views have substantially
larger features, around 44–50 pixels per square. Detecting all IDs does not certify
subpixel coordinate accuracy.

The target is small in these images. This is not proof of a wrong mounting height
or warped paper. The board appears supported in the inspected images, and the
user's measured 100 mm scale is accepted. An overhead image cannot certify
submillimetre flatness. Earlier rotation evidence is affected by the demonstrated
detector bias and cannot diagnose a hardware defect on its own.

A larger, accurately configured target is a useful controlled comparison.
Doubling linear dimensions gives a 532×380 mm pattern with 76 mm squares and
60 mm markers, approximately doubling native sampling at the same location.
A3 is only about 1.41 times A4 in each dimension. A closer target also improves
sampling, but capture must cover the actual working volume and image regions.
These are sampling estimates, not a guarantee of correcting the remaining errors.
See [Calib.io](https://calib.io/blogs/knowledge-base/calibration-best-practices)
and [mrcal](https://mrcal.secretsauce.net/how-to-calibrate.html) capture guidance.

## Published tolerances

These are tool-specific recommendations, not one industry acceptance standard:

| Source | Published guidance | Metric and qualification |
| --- | --- | --- |
| [MathWorks](https://www.mathworks.com/help/vision/ug/using-the-stereo-camera-calibrator-app.html) | Below 1 px generally acceptable | Mean training reprojection distance, not RMS or fresh cross-camera error |
| [Stereolabs](https://docs.stereolabs.com/docs/integrations/opencv/zed-open-cv-calibration) | Below 0.5 px good; 0.5–1 px acceptable | Live reprojection RMS; stereo display combines left mono and left→right errors |
| [ROS](https://github.com/ros-perception/image_pipeline/blob/rolling/camera_calibration/doc/tutorial_stereo.rst) | Below 0.25 px acceptable; below 0.1 px excellent | RMS vertical disparity in rectified pixels; projection scale matters |
| [Basler rc_visard](https://docs.baslerweb.com/stereovisard/rc_visard/en/camera_calibration) | Typically below 0.2 px | Product-specific calibration/verification guidance, not our P95 statistic |

The Stereolabs [checker source](https://github.com/stereolabs/zed-opencv-calibration/blob/main/stereo_checker/src/main.cpp)
combines errors as `sqrt((left_mono_RMS² + left_to_right_RMS²)/2)` and does not
require the opposite direction. Our separate bidirectional 1 px requirement is
more demanding than that combined score. ROS's [implementation](https://github.com/ros-perception/image_pipeline/blob/rolling/camera_calibration/src/camera_calibration/stereo_calibrator.py)
reports vertical RMS, unlike our median/P95. None of these sources endorses the
exact median <0.5 px and P95 <2 px combination used here.

Keep existing limits during this correction. Native 1 px has recognizable
precedent. Our full-field perspective check also includes strongly magnified
edge rays, some outside the displayed viewport, so its stated output domain
matters. Cropping a preview does not repair those rays or qualify omitted areas.

The proposed 5 mm typical / 10 mm flagged physical-error targets are provisional
engineering goals for this bench, not sourced standards or measured performance.
Validate known distances/positions across the working region independently of
the calibration fit. Vertical alignment alone does not establish depth scale.

## Evidence and remaining work

The latest remote report remains `docs/bug-report-edge-verification-progress.md`,
modified 00:28 AEDT on 3 November. Its progress/retry defects were already handled
locally. Its no-established-detector-defect statement is superseded by this audit.
No remote code, camera owner, session or candidate was changed here.

Complete unfiltered outputs are under the ignored `output/code-audit-20261103/`:
`detector/`, `geometry/`, `pipeline_benchmark.json`, `native_recovery_benchmark.json`,
`production_fix_benchmark.json`, and `threshold-research.md`. Historical detector
source is archived there for reproducing old experiments.

The full Python suite passed 125 tests and two subtests. Targeted corner tests and
Ruff also passed. One initial offline pinhole test failure was independently
traced to its aliased single-sample synthetic renderer: old and new detectors both
had about 0.35 px true-coordinate RMS. Fourfold rendering and area downsampling,
with identical geometry/poses and no extra blur, reduces error to about 0.085 px.
The complete single/stereo workflow then passes with 24 views/pairs, no rejections,
about 0.08 px training RMS and baseline 59.976 mm against 60 mm truth. Acceptance
checks were not weakened. See `offline-test-audit/` for all controlled variants.

An OpenCV reference on 55 naturally complete 24-corner training pairs reproduces
the fixed-intrinsics result with both `registerCameras` and `stereoCalibrate`.
Joint intrinsic/extrinsic optimization improves retrospective checks to 31/36,
but five older checks still fail. The legacy `stereoCalibrate` API cannot process
these partial views with unequal point counts; its equal-count cohort omits 21
training views and is a reference, not a drop-in replacement. Complete results
are in `stereo-reference/`. No solver change has been promoted.

Historical edge residuals remain under investigation. Neither physical depth
accuracy nor a new live nine-region pass has been established.

## Subsequent independent model and coverage checks

An isolated mrcal 2.5.2 numerical environment tested its established cubic
splined-stereographic model (16×10 knots, 170° horizontal domain) on all 76 corrected
training views, all unequal corner sets and the same 39 training exclusions.
Following the [documented sequence](https://mrcal.secretsauce.net/splined-models.html),
a stereographic fit initializes the core, which is then frozen for spline fitting.
Board geometry stays planar, no additional outliers are removed, and all 36 checks
stay outside fitting. The original perspective focal scale is retained when
comparing vertical errors. No production dependency or solver changed.

The final saved spline fit has **0.227 px active-point radial training RMS**, but
passes only **7/16 historical checks and 20/20 supported checks**. Its worst
lower-right P95 is 14.258 px and cross-camera RMS reaches 3.304 px. It is rejected
as a replacement. A more flexible model and a lower fitting residual do not
establish improved calibration. The library's reported 0.153 objective RMS uses
a denominator including inactive observations and regularization; it must not be
compared directly with radial pixel RMS. A separate audit recomputed the latter
from the stored model and all 3,565 retained training corner observations.

Direct native-coordinate support measurements show that the worst lower-right
corners lie outside the convex hull of retained training observations. For
`c3b8c5d722c9`, the maximum outside distance is 46.47/46.88 px in the left/right
eye; for `4a99f9eec82d`, 32.47/45.42 px. This establishes extrapolation beyond
observed training support, not its unique responsibility for the errors. It also
does not make every point inside the hull well constrained. The spline model's
conditional uncertainty is not a physical error guarantee or hardware diagnosis.

A new passive native frame **287066**, fetched at 03:07 AEDT after fitting, passes
the corrected native model: 24 shared corners, rectified median/P95 0.329/0.826 px,
native L→R/R→L RMS 0.606/0.668 px. It shows the current supported board at the same
general right-table placement; it does not test the extreme lower-right region.
The user deferred the requested move to that region. Fresh edge observations and
independent physical measurements remain necessary before claiming full success.

Artifacts: `mrcal_reference.py`, `mrcal-reference/`, `measure_edge_support.py`,
`training_edge_support.json`, `latest-live.png`, and `fresh-native-check.json`.
