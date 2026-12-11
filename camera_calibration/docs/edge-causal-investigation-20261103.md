# Edge failure causes and partial repair, 3 November 2026

Later update: [native OpenCV transition and remaining-case investigation](native-opencv-transition-20261103.md)
replaces the custom postpasses at the user's explicit request. The measurements
below describe the preceding bounded-refinement checkpoint, not current behavior.

The investigation identified and repaired two detector orchestration defects:
over-refinement of already-localized native corners, and an incorrect inverse
resize coordinate mapping. The remaining five saved failures contain a coherent
stereo mismatch amplified by perspective rectification. Their unique physical
source is still unproven. A controlled noise experiment also shows that the
current full-field rectified-pixel gates are demanding at these extreme angles.
Those gates have not been relaxed.

The final local code passes **11/16 saved checks and 20/20 supported-board checks**,
compared with 10/16 and 19/20 before this patch. All 224 per-eye detected-ID sets
are unchanged. These are retrospective comparisons, not fresh qualification of a
new live candidate. The remote app, captures and candidate history are unchanged.

## Confirmed detector defects and implemented correction

OpenCV `CharucoDetector` already localizes chessboard corners using adaptive
support. Our unconditional tight extra `cornerSubPix` solve treated those
measurements like unrefined seeds. In skewed patches, continued iteration can
move the result toward nearby marker structure. An unchanged native result could
also trigger an unnecessary larger-window search.

For left corner 1 of `0dc10ab771c2`, successive fixed-window iterations trace:

| Stage | Native image position |
| --- | --- |
| OpenCV ChArUco output | (236.391, 103.200) |
| One extra iteration | (236.102, 103.265) |
| Five iterations | (235.832, 103.250) |
| Thirty iterations | (236.067, 101.641) |
| Old final result | (236.049, 101.651) |
| Default stopping criteria | (235.911, 103.292) |

Default stopping alone is insufficient: corner 6 still drifts by over two pixels.
The fix therefore distinguishes the initialization source:

- Raw native-resolution ChArUco output gets OpenCV's default stopping criteria
  (30 iterations, 0.1-pixel convergence) for the optional 3-pixel-half-window
  update. If that update exceeds one native pixel, retain the original native
  measurement. Do not widen the window merely because it did not change. Preserve
  valid native measurements when an additional window cannot fit near the border.
- Contrast/scale-derived seeds keep the existing original-image 3→7→3 recovery
  behavior. They have not yet been localized in the same grayscale pixels.
- Scaled coordinates now use `(u + 0.5) / scale - 0.5`, the inverse pixel-centre
  convention of resize. Plain division added 0.167 px at 1.5× or 0.25 px at 2×
  before refinement. This error cannot explain failures occurring at raw scale 1.

The one-pixel update budget is a conservative image-local guard supported by the
known-geometry and recorded-image comparisons; it is not an industry acceptance
threshold. All corner estimation still uses native OpenCV algorithms. No corner
is moved toward a fitted camera model, temporal prediction, or ideal board grid.

The default convergence setting and adaptive refinement are visible in the
[versioned ChArUco implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/objdetect/src/aruco/charuco_detector.cpp).
The algorithm being bounded is the standard
[OpenCV subpixel implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/imgproc/src/cornersubpix.cpp).

## Ground truth separates a code failure from a board hypothesis

A virtual fisheye camera and exactly planar board were rendered at a similarly
skewed pose. The real calibration supplies only representative scenario
parameters; the virtual geometry defines its own exact image coordinates.
Fourfold supersampling, correct pixel-centre offsets, and one-native-pixel
Gaussian blur give 24 visible corners.

The old tight postpass has **0.582 px RMS and 2.254 px maximum localization error**.
Even an exact input corner is displaced by the algorithm. Doubling supersampling
to 8× reproduces the failure, with 2.269 px maximum. The new complete detector
passes unchanged requirements of RMS <0.2 px and maximum <0.4 px on this case.
The four existing small blurred-board cases also pass; simply removing every
extra refinement stage had failed those cases.

A separate original-pixel crop reproduces the two wrong movements without any
camera model. Both new image regressions fail the archived implementation and
pass the correction. Existing skewed/contrast-seed recovery remains covered.
Additional known-geometry tests exercise 1.5× and 2× detection paths. A forced
1.5×-only search cannot detect enough corners in some severely blurred examples;
the production multiscale search retains its other options.

These fixtures verify the software contribution. They do not establish the true
subpixel locations or surface shape of every real recorded board.

## Exact replay and remaining failures

The original 92 PNG hashes match the preserved remote snapshot. The complete
76-view fit and leave-one-out stability workflow were rerun after the final
change. Stability passes at **0.485953 px**, below the existing 0.5-pixel limit.
All 16 saved native geometry checks pass; five still fail rectification.

| Measurement | Before | Final local code |
| --- | ---: | ---: |
| Training left / right / stereo RMS | .260906 / .212476 / .297241 px | .248101 / .211103 / .288299 px |
| Saved checks passing all gates | 10/16 | 11/16 |
| Separate supported checks passing all gates | 19/20 | 20/20 |
| Upper-left `0dc10ab771c2` median / P95 | .496638 / 8.643384 px | .402657 / 1.987651 px |
| Lower-right `c3b8c5d722c9` median / P95 | 1.602471 / 3.993741 px | 1.567419 / 3.772108 px |
| Lower-right `4a99f9eec82d` median / P95 | 1.817956 / 7.568155 px | 1.745475 / 6.187868 px |

The upper-left P95 now passes with a small margin. Its maximum is still **7.229 px**;
passing median/P95 must not be described as every corner aligning. The three
remaining upper-right median failures are **0.689, 0.794 and 0.653 px**. No failed
point or failed view is removed from these reports.

## Why the remaining mismatch is not just arithmetic or ordinary random noise

The established perspective mapping has local vertical sensitivity approaching
9.5 rectified pixels per native pixel in the old edge checks. Earlier independent
direct OpenCV evaluation reproduced the mapping to numerical precision. This
amplification is a property of the chosen projection, not a conversion-rounding
error. It makes modest native errors look large at the edge.

To separate detector bias from fitting bias, all 112 representative poses were
rendered with a known, static, exactly planar target and one consistent virtual
fisheye rig. Both eyes are simultaneous. The 76 synthetic training poses and
36 synthetic checks remain separate.

- Exact projected points recover the virtual geometry: all 36 checks pass; the
  two lower-right P95 values after fitting are about **0.0000073 px**.
- Rendering and the pre-patch production detector give **35/36** passes. A local
  corner problem remains, but the broad real lower-right offset is absent.
- Default native adaptive ChArUco gives **36/36** in that synthetic experiment.
  This does not make it a general replacement: on the real originals its complete
  refit passed only 9/16 saved and 18/20 supported checks.
- Evaluating exact synthetic check coordinates against the model fitted from
  pre-patch detections gives 36/36 passes and lower-right P95 around **0.087 px**.
  Thus this controlled image model does not reproduce the broad calibration bias
  found in the real measurements.

Next, 32 independently seeded experiments added Gaussian image-point noise with
sigma **0.2 px per axis** to the virtual observations, using the real per-eye IDs
and retained training masks. Resulting training RMS is approximately 0.26–0.29 px,
similar to the real fit. This is a conditional noise model, not a claim that real
camera noise is independent or Gaussian.

| Quantity | First lower-right pose | Second lower-right pose |
| --- | ---: | ---: |
| Simulated signed native-equivalent mean, min–max | −.221 to +.356 px | −.198 to +.293 px |
| Observed pre-patch signed mean | −.576 px | −.662 px |
| Simulated median rectified P95 | 2.783 px | 2.416 px |
| Simulated complete checks passed | 4/32 | 5/32 |

The real coherent offset is outside the observed range of these simulations;
ordinary independent noise is not a sufficient explanation under these
assumptions. Conversely, the current perspective-pixel gates reject most of the
simulated noisy cases even with correct underlying lens/rig/board assumptions.
This supports revisiting the acceptance policy for extreme fields of view. It
does not justify declaring the real bias acceptable or silently relaxing limits.
The simulation cannot rule out remaining detector bias, asymmetric optics,
noncentral projection, target error, movement or timing effects.

## Other physical/model hypotheses tested

- A native per-pose stereo fit finds descriptive rig variation: median rotation
  difference about 0.19° and translation difference 1.22 mm across training poses.
  Per-view pose estimates are noisy and assume a planar board; these numbers are
  not evidence that the physical rig moved. Residuals increase with tilt, but
  foreshortening, image location, target shape and range remain confounded.
- The established mrcal two-parameter stable-board-warp model, with its previous
  spline intrinsics frozen, infers a roughly 0.317 mm corner-grid depth span.
  Training radial RMS improves .226598→.215236 px, but lower-right errors do not
  improve. This conditional fitted shape is not a flatness measurement. It shows
  that this simple consistent-bow explanation is insufficient in that model;
  variable flex or other target errors remain possible.
- Updated native pinhole/rational fits do not solve the problem. Their full-domain
  inverse checks fail; the rational diagnostic passes only 6/16 saved and 18/20
  supported checks. OpenCV's omnidirectional stereo API also fails on the variable
  training counts with a matrix reallocation error. No missing points are padded
  or discarded to turn those experiments into a production replacement.
- Stock four-quad corner refinement and a smaller fixed subpixel window fail the
  independent blurred/skewed image tests. The successful patch keeps native
  algorithms and limits their use according to the source of the seed.
- Board-masked background features show small changes between early and late
  captures, generally tenths of a native pixel. Scene movement, lighting and
  tracking error prevent attributing these to optical or mechanical drift.
  A read-only V4L2 controls query was denied by the remote device permissions;
  autofocus state was not verified. No hardware settings were changed.
- Repeating the supported rotation comparison with corrected observations does
  not show strong per-corner correlation in either printed-ID or nearby-image
  coordinates. Earlier conclusions from the biased detector must not be used as
  proof of a physical cause. These supported poses still miss the extreme edge.

This follows the distinction in the
[mrcal diagnostic guidance](https://mrcal.secretsauce.net/how-to-calibrate.html):
residual patterns and cross-validation can expose a model/data mismatch, while
target shape, synchronization, rolling shutter and noncentral behavior need
discriminating evidence. The saved captures do not uniquely identify one of them.
The deferred stationary capture at the actual failing footprint remains the next
physical discriminator; replacing the support board is not supported by the
present evidence.

## Validation and scope

- **133 tests and two subtests pass**; Ruff and diff whitespace checks pass.
- All 76 training views and 224 per-eye detected-ID sets are preserved in the
  112-image before/after comparison. Failed checks are unfiltered.
- Alternating old/new detection on the same 112 decoded images gives median
  **9.40→9.43 ms**, P95 **120.98→119.13 ms**. There is no meaningful latency change
  in this measurement; timings are hardware/load dependent.
- Detector provenance records the new bounded native behavior. Source images,
  immutable historical candidates and existing validation thresholds are unchanged.
- The remote app has not received this local patch. A new fitted candidate still
  requires fresh verification; no synthetic or historical check was credited.

Scripts, input/output manifests, complete metrics, rejected alternatives, the
synthetic renderings, noise trials and replay are in
`output/edge-causal-experiments-20261103/`. Earlier evidence is linked from
[the preceding diagnosis](remaining-edge-diagnosis-20261103.md).
