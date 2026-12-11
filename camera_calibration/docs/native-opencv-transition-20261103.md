# Native OpenCV transition and remaining-case investigation, 3 November 2026

Follow-up: [pose versus code investigation](pose-versus-code-investigation-20261103.md)
isolates the changed intrinsic fit, reviews the supplied older code, and fixes a
separate pose-convergence defect using native fisheye PnP. Supported checks now
pass **19/20**; saved checks remain **9/16**. The measurements below describe the
preceding native-detector checkpoint `3291ec1`.

Detection now returns OpenCV's native ChArUco measurements. The custom extra
corner passes, stalled-point retries, displacement guards, and experimental
support-selection rules are absent from production. This implements the explicit
request to use established native OpenCV detection and calibration, including
where the native implementation does not satisfy the previous accuracy targets.

The final native replay passes **9/16 saved checks and 18/20 supported-board
checks**. Seven saved checks still fail. This is not a claim that every edge is
fixed or that the physical target is responsible. No validation observation or
acceptance limit was changed, and no historical result was overwritten.

## Implementation and version

The locked package is `opencv-contrib-python==5.0.0.93`, reporting OpenCV 5.0.0.
The [official latest release](https://github.com/opencv/opencv/releases/tag/5.0.0)
was checked during this investigation. The current development branch contains
additional monocular fisheye changes; its numerical behavior was not tested, and
it must not be conflated with the released version.

- `aruco.CharucoDetector.detectBoard` owns interpolation, adaptive support and
  subpixel localization. Its returned coordinates are not post-processed.
- Marker refinement remains disabled during ChArUco interpolation, following
  [OpenCV's ChArUco guidance](https://docs.opencv.org/4.13.0/df/d4a/tutorial_charuco_detection.html).
  Native board-assisted marker recovery is enabled with `tryRefineMarkers`.
- Scale/CLAHE searches only recover marker evidence. For a non-original search
  image, marker coordinates are mapped back with `(u + .5) / scale - .5`, then
  the native detector localizes ChArUco corners on the original grayscale image.
  No interpolated/resized ChArUco corner is used directly as a final measurement.
- Candidate selection compares the actual original-image native results. A
  scale/contrast candidate that loses support cannot erase an earlier valid
  partial board. A regression reproduces the case where 20 apparent transformed
  corners become nine native corners while a 12-corner raw result remains valid.
- The native adaptive-threshold maximum is 53 pixels. A controlled comparison
  using the 23-pixel default changed seven per-eye ID sets, including lost edge
  detections. The 53-pixel configuration preserves all 224 ID sets. This is a
  documented OpenCV marker-detection parameter, not a custom corner estimator;
  native corner-window and stopping parameters remain at their defaults.
- The legacy marker preview now uses native ArUco subpixel refinement and native
  board-assisted recovery on the original image. Its custom postpass is removed.
- Intrinsics use `cv2.fisheye.calibrate` (or native `cv2.calibrateCamera` for the
  explicitly selected pinhole family). Stereo extrinsics use
  `cv2.registerCameras`, which accepts unequal per-eye object/image point sets.
  No mrcal model or experimental estimator was added to production.

Capture orchestration, input validation, training-only outlier policy and reporting
remain application responsibilities. The existing finite rectification viewport
is also unchanged: its rotations come from native `fisheye.stereoRectify`, while
its output focal scale is an explicit display/measurement convention. Direct
native rectification at that same projection agrees numerically. Replacing the
viewport with a heavily zoomed-out native estimate would change the pixel-error
scale and cannot be presented as fixing alignment.

## What causes the three upper-right failures?

The detailed causal measurements below use the preceding local checkpoint
`5b79fc0`, with frozen fitted intrinsics, before the native transition. They are
diagnostics, not independent subpixel ground truth for the physical print.

| Capture | Left / right reprojection RMS | Left variance explained by checker polarity | Right variance explained |
| --- | ---: | ---: | ---: |
| `0f960e2c1af6` | .610 / .175 px | 74.1% | .19% |
| `7ca4e32a3f7f` | .539 / .163 px | 53.6% | .76% |
| `1deaaaf4e9f4` | .581 / .243 px | 78.7% | 1.04% |

The error alternates with black/white corner polarity, mainly in the left eye.
It is different from the same-direction lower-right mismatch. Reusing exactly
the selected marker evidence with native original-image ChArUco localization
preserves all IDs in these three comparisons and lowers their frozen-model
rectified medians from .689/.794/.653 to .482/.371/.346 pixels.

OpenCV's adaptive half-windows here are generally 4–6 pixels. The extra fixed
3-pixel pass shrank that support and strengthened the alternating error. The
native support calculation was independently reconstructed for inspection and
matched native coordinates exactly across all 5,294 observed corners. That
diagnostic reconstruction is not part of production.

This establishes a software localization contribution. It does not identify the
entire physical source of the underlying pixel pattern:

- Red/blue channel differences are smaller than the observed error, and every
  channel retains the left/right asymmetry. Simple channel displacement is
  insufficient; wavelength-dependent blur and image processing remain possible.
- Exact planar synthetic targets at representative upper-right poses, with
  isotropic and anisotropic Gaussian blur, produce only .030–.042 pixel detector
  RMS. Those blur models do not reproduce the real alternating pattern.
- Smooth board bending alone does not naturally predict checker-polarity
  alternation. Printed edge shape, asymmetric optical response and camera image
  processing are still possible contributors. Photographs cannot establish
  submillimetre target flatness.

## What causes the two lower-right failures?

Before the native transition, all common corners in each lower-right check had
the same sign of native-equivalent epipolar error: means −.545 and −.607 pixels.
The error is amplified by the wide-angle perspective projection. Some corners
extend roughly 33–47 pixels beyond the retained training convex hull.

It is not solely an extrapolation finding. Within a 120-pixel neighborhood of
the failing board centers, 93/99 original training correspondences from six
poses have mean error about −.39 pixels, with about 98% negative. Thus a regional
mismatch already exists in the training measurements. Those poses cover all
24 printed IDs and tilts of roughly 24–55 degrees; this still does not uniquely
separate lens-model error from target-induced calibration bias.

Corresponding points on a static bent board still obey correct stereo epipolar
geometry. Board deformation could bias a calibration that assumed a planar
training target; deformation is not itself a direct reason for the frozen
epipolar constraint to fail on a check image.

The following controlled alternatives were examined using training data only:

- **Native fisheye parameter/cohort checks:** 19 fits examined reduced distortion
  order, early/late and alternating halves, lower-tilt and more-distant views,
  board aspect ratios .98–1.02, and shear −.01–.01. None supplies a general
  repair. A three-coefficient fit failed native conditioning checks and remains
  recorded as a failure. Aspect/shear hypotheses generally worsen the training
  objective and do not remove both lower-right median failures.
- **Established mrcal 2.5.2 spline models:** a coarse 10×8 planar fit reduces
  lower-right median/P95 to .418/1.312 and .593/2.583 pixels. Jointly estimating
  mrcal's standard two-parameter board warp reduces these to .318/1.242 and
  .340/1.308. The latter passes both lower-right checks but only 12/16 overall.
- **Cross-validation:** the coarse warped fit from alternating training halves
  gives lower-right P95 around 1.38/1.46 for one half, but 11.78/13.95 for the
  other. Finer spline models also extrapolate poorly. The inferred warp
  parameters are roughly −.5/−.34 mm, but are conditional fitted parameters,
  not a physical measurement. Joint lens/shape fitting is not proof of a bowed
  board, and these models were not deployed.
- **Static background:** standard SIFT with temporal support finds a handful of
  nearby stationary features with similarly negative residuals. The exact
  failing footprint is obscured by a live monitor/background exclusion. Sparse
  repeated nearby features support investigating a broader model bias but do
  not discriminate the exact failure or eliminate motion effects.

These checks follow the residual-pattern and cross-validation approach described
by [mrcal's calibration guidance](https://mrcal.secretsauce.net/how-to-calibrate.html).
The saved data do not support a unique physical diagnosis. The deferred stationary
capture at the actual failing footprint remains useful; replacing the board is
not justified by this evidence alone. Read-only device identification reports a
generic USB camera (VID/PID `1bcf:2d4f`), which does not establish its sensor,
shutter synchronization or focus behavior.

## Native implementation parity and upstream limitations

Independent checks reproduced the preceding all-76 native stereo fit exactly,
including separate per-eye retained points, returned R/T and RMS. Direct
projection reproduces per-view errors to approximately 5e-13 pixels. Tightening
termination gives the same result. On 55 naturally complete views, the legacy
`fisheye.stereoCalibrate` and `registerCameras` results agree to numerical
precision. That smaller cohort is an API comparison, not a substitute fit.
The same audit is rerun against the final native observations and preserved in
`native-implementation-parity/`: all 76 views / 1,787 retained points per eye
reproduce R/T and stereo RMS exactly, and all 5,294 observed-point mappings agree
within 4.55e-13 pixels. The final naturally complete legacy cohort has 54 views;
its RMS difference is 3.18e-12 pixels and translation difference 6.89e-8 mm.

The implementation of `registerCamerasImpl` is identical in the downloaded
5.0.0 and current 5.x sources. The newer monocular fisheye development code has
normalization, pose-refinement and conditioning changes whose effects were not
tested here. No unsupported claim that upgrading fixes the edges is made.

The alternative native `calibrateMultiview` API was also tested. Its documented
missing-point sentinels are unsuitable in the inspected implementation: the
all-76 millimetre input falsely triggers a collinearity error; the equivalent
metre input returns approximately 124.9-pixel RMS. These upstream issues do not
occur in the application's ragged `registerCameras` path. No missing coordinates
were invented or truncated to obtain a result. See the
[versioned native API](https://github.com/opencv/opencv/blob/5.0.0/modules/calib/include/opencv2/calib.hpp)
and [multiview implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/calib/src/multiview_calibration.cpp).

## Final replay and tests

All 92 original PNG hashes match the preserved remote snapshot. All 76 training
views and all 224 detected-ID sets in the 112-image comparison are preserved.
The complete fit and 76-view leave-one-out check were rerun with the final code.
Stability passes at **.493622 pixels**, close to its unchanged .5-pixel limit.

| Measurement | Previous local `5b79fc0` | Native OpenCV |
| --- | ---: | ---: |
| Training left / right / stereo RMS | .248101 / .211103 / .288299 | .224458 / .224831 / .290145 |
| Saved complete checks | 11/16 | 9/16 |
| Supported complete checks | 20/20 | 18/20 |
| Saved native geometry checks | 16/16 | 16/16 |
| Upper-right `0f96` median / P95 | .689 / 1.589 | .457 / .813 |
| Upper-right `7ca4` median / P95 | .794 / 1.733 | .511 / .934 |
| Upper-right `1dea` median / P95 | .653 / 1.453 | .435 / .940 |
| Lower-right `c3b8` median / P95 | 1.567 / 3.772 | 1.104 / 3.284 |
| Lower-right `4a99` median / P95 | 1.745 / 6.188 | 1.157 / 3.937 |

The seven final saved failures are `0dc10ab771c2`, `7ca4e32a3f7f`,
`637eaa3e7a52`, `58d15ce6ed99`, `380ee40ae412`, `c3b8c5d722c9`,
and `4a99f9eec82d`. The native implementation was adopted per the explicit
implementation requirement, not selected for maximizing old check passes.

The final suite reports **130 passed, two subtests passed, eight expected
failures**. Ruff and diff whitespace checks pass. Eight new parity cases verify
that final corner coordinates exactly equal native original-image output.
Existing partial-board, marker-recovery and known-geometry calibration checks
remain active.

The eight expected failures retain the previous small/blurred-board requirements
of RMS <.2 and maximum <.4 pixels. Native OpenCV yields RMS .207–.364 and maximum
up to .827 pixels. They are explicitly marked strict expected failures rather
than weakening the requirements or adding a custom correction. This is a measured
upstream limitation for these specific synthetic images, not a universal accuracy
bound or an industry specification. Obsolete tests of removed custom helpers
were removed; the new skewed and recorded-junction image regressions still pass.

Alternating old/new detection on identical decoded images gives median
**9.11→9.15 ms**, P95 **118.16→117.38 ms**; no meaningful latency change was
observed. Every rejected detector variant and every failed check is retained in
the diagnostic artifacts. Broader custom support strategies were rejected before
the explicit native-only instruction because full replay regressed despite good
synthetic-fixture results.

The remote app has not been restarted or updated. Its captures, old candidate
history and verification credit are unchanged. A new final candidate still needs
fresh nine-region verification; saved/synthetic checks do not supply that credit.

## Reproduction artifacts

`output/remaining-cases-20261103/` contains the per-case images/metrics, 19 native
sensitivity fits, mrcal models and training splits, independent image/source and
background reviews, rejected variants, final native replay, test logs, parity
audit, timing and a source/input hash manifest. The earlier diagnostic experiments
use checkpoint `5b79fc0`; their custom-detector scripts require that checkout in
an isolated worktree. Final scripts `benchmark_native_opencv.py`, `replay.py` and
`native-implementation-parity/audit.py` use the native transition code.
