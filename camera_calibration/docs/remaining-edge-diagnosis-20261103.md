# Remaining edge-alignment diagnosis, 3 November 2026

Later update: [causal investigation and partial repair](edge-causal-investigation-20261103.md)
implements a narrower native-refinement fix and corrects resize coordinates.
That local code passes 11/16 saved and 20/20 supported checks. The account below
records the preceding investigation; its no-promotion status is historical.

The remaining failure has two demonstrated contributors: additional corner
refinement corrupts a few upper-left measurements, and perspective rectification
strongly enlarges a coherent lower-right stereo mismatch. The physical source of
the latter is not identified. **No further detector/model replacement is promoted
by this investigation.** The current corrected code still passes only 10/16 saved
checks and 19/20 separate supported-board checks; these are historical regression
results, not fresh verification credit.

This supplements [the native-refinement audit](native-corner-refinement-audit-20261103.md).
Its removal of the custom warped-patch algorithm remains valid. The new evidence
shows that the remaining native OpenCV calls also need better orchestration;
using a native algorithm does not guarantee that an additional invocation helps.

## Reproduction and provenance

- Local source: `41871e5`, including detector correction `7325b6a`.
- Remote session: `20261102_231714_262705`, candidate `22a62adee747`.
- Exact active training snapshot: 76 original stereo images. All 16 other saved
  images and 20 additional supported-board images are evaluation only.
- The complete local replay re-detects the originals and runs the actual fitting
  and leave-one-out stability workflow. Stability passes at 0.468125 px, while six
  historical saved checks still fail rectification. All 16 pass native geometry.
- Remote read-only recheck: same candidate, 76 training/16 validation captures,
  phase `validating`, capture unpaused. The latest remote bug report still says
  no detector defect was established; the local image evidence now supersedes
  that numerical conclusion. The controller/progress fixes remain separate.
- Source PNGs, source observations, old candidates and acceptance thresholds are
  unchanged. No camera device was reopened and no remote application was restarted.

## Upper-left: additional refinement can choose the wrong image structure

Capture `0dc10ab771c2` initially uses raw, native-resolution OpenCV ChArUco output
in both eyes. OpenCV has already refined those chessboard corners using windows
limited by nearby marker support. Our additional fixed 3-pixel-half-window pass
can converge to a different nearby structure.

| Left-eye corner | OpenCV adaptive location | Additional refinement | Displacement |
| --- | --- | --- | ---: |
| 6 | (187.065, 143.493) | (187.225, 145.663) | 2.177 px |
| 1 | (236.391, 103.200) | (236.049, 101.651) | 1.585 px |

The original pixel patches show the second locations displaced from the visible
junctions toward adjacent white/marker-border structure. The wrong ID6 result is
stable under nine nearby starting seeds: convergence stability alone does not
establish accuracy. Right-eye ID1 also changes through the 7→3 near-stall recovery.

IDs 6 and 1 account for **96.36%** of this frame's squared rectified discrepancy.
For the same 21 shared IDs and frozen model, using native adaptive measurements
changes median/P95 from **0.497/8.643 to 0.404/1.561 px**. The maximum remains
**7.118 px**; the P95 pass must not be described as every corner aligning.

OpenCV's implementation already calls `cornerSubPix` during ChArUco detection.
Its adaptive support and the extra fixed support differ. Tightening its stopping
criteria or changing zeroZone does not resolve these cases. See the
[OpenCV implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/objdetect/src/aruco/charuco_detector.cpp)
and [native subpixel implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/imgproc/src/cornersubpix.cpp).

## Lower-right: a coherent mismatch exists before rectification

The diagnostic below measures ray disagreement using stereo epipolar geometry.
Its native-equivalent normalization expresses the angular mismatch on a local
sensor-pixel scale; it is not the board-based bidirectional RMS acceptance metric.

| Saved capture | Native-equivalent signed mean / RMS | Rectified median / P95 |
| --- | ---: | ---: |
| `c3b8c5d722c9` | −0.576 / 0.620 px | 1.602 / 3.994 px |
| `4a99f9eec82d` | −0.662 / 0.718 px | 1.818 / 7.568 px |

This is a same-direction mismatch across much of each board, not just one bad
point. Stock corner methods change individual locations but do not remove it.
The worst corner's rectified vertical coordinate has local sensitivity up to
**9.50 rectified pixels per native pixel** in one eye. This is a directional
Jacobian norm, not a universal scale factor for every error.

For a rectified ray, perspective y is proportional to `tan(phi)`; sensitivity
grows as `sec(phi)^2` toward the perspective horizon. An established transverse
equirectangular/LATLON projection, at the same central angular scale, reduces the
two P95 values to **2.067 and 2.903 px**. It still leaves mismatch. Independent
`mrcal.project` evaluation exactly reproduced this alternative mapping. See
[mrcal stereo geometry](https://mrcal.secretsauce.net/stereo.html) and
[lens model definitions](https://mrcal.secretsauce.net/lensmodels.html).

Many old edge corners are outside the displayed perspective viewport, but simply
omitting them would change the question being tested. One lower-right frame also
fails the median limit inside the viewport. No crop, scale change, alternative
projection, or removed validation corner is used to obtain an acceptance pass.

An additional check used stock OpenCV SIFT descriptors, mutual ratio matching,
and independent five-point essential-matrix RANSAC on the original stereo images.
In the lower-right regions, 129 and 122 consistent feature matches have signed
native-equivalent medians **−0.925 and −0.882 px**, respectively. These are not
ChArUco corner measurements and support a broader mismatch. They are not subpixel
ground truth: feature localization, correspondence selection and capture motion
remain possible contributors. Unfiltered correspondences, rejected matches and
projection-domain failures are recorded; none affects calibration or validation.

## Why proposed replacements were not promoted

All full comparisons fit only the same 76 training frames. No held-out corner is
removed or fitted. Every detector candidate preserves all 224 per-eye ID sets.

| Detector | Saved checks | Supported checks | Training left / right / stereo RMS |
| --- | ---: | ---: | ---: |
| Current native 3, near-stall 7→3 | 10/16 | 19/20 | .261 / .212 / .297 px |
| Native adaptive, tighter convergence throughout | 12/16 | 14/20 | .234 / .235 / .298 px |
| Native adaptive plus 3, retaining adaptive when update exceeds 1 px | 9/16 | 18/20 | .264 / .218 / .302 px |
| Current path with 1 px guard on raw native-resolution seeds only | 9/16 | 19/20 | .263 / .215 / .299 px |

Pure adaptive refinement also fails all four independent small-board
known-geometry accuracy cases. Tighter convergence makes their localization worse.
The bounded variant passes those cases and the affected test run (12 tests, two
subtests), but the original-image refit exposes the regressions above. Its pooled
saved-check rectified RMS improves **1.489→1.122 px** and maximum **14.752→7.863 px**;
supported-check RMS worsens **0.494→0.565 px**. This is not a demonstrated general
fix. Selecting the method merely by the number of old checks passed would also
be inappropriate.

The full adaptive variant reuses selected marker evidence with stock
`CharucoDetector.detectBoard` on the original grayscale image. Resize reversal
uses `(u + .5) / scale - .5`; plain division in the current path omits the pixel
centre offset (0.167 px at scale 1.5, 0.25 px at scale 2 before refinement).
This coordinate issue cannot explain the raw/native upper-left example. The
combined replacement experiment does not justify promoting that whole path.

A separate training-only five-DOF epipolar fit, followed by necessary training-only
baseline-length recovery, also fails to provide a general repair: **26/36** full
checks versus **29/36** for the current baseline. This diagnostic uses all retained
training correspondences and does not establish a physical rig rotation error.
Native joint fitting on a limited common-count cohort and an independent mrcal
spline fit were already recorded in the earlier audit; neither solves all edges.

## What can and cannot be attributed to the physical setup

The worst lower-right corners extend about **46–47 native pixels beyond the
retained training convex hull**. This establishes extrapolation, not proof that
coverage is the sole cause. Low training RMS and fit stability cannot establish
accuracy outside the measured region.

The current supported-board live image has left-eye corners around
`x=807–908, y=356–436`; it does not revisit the failing extreme-edge footprint
(including a left corner near `x=1158, y=602`). Existing supported checks therefore
cannot resolve that remaining question.

A correctly measured 100 mm bar supports scale in its measured direction. It does
not prove flatness, both-axis print scale, or image localization accuracy. Equally,
the observed residual does **not** prove that the cardboard is bent. With correct
camera geometry, corresponding points on an arbitrary static 3D surface still
obey epipolar geometry; board bending could bias a planar calibration indirectly,
but does not directly invalidate that constraint.

Current evidence cannot distinguish residual lens-model/coverage error, biased
training geometry, and movement or timing effects in the old handheld images.
The most discriminating next measurement remains a stationary supported board at
the actual failing lower-right footprint, followed by an in-plane rotation at
approximately the same location and distance. That new capture was deferred by
the operator; this investigation does not assume it occurred. Do not replace the
support or blame camera height on the present evidence. Target size and distance
affect sampling and coverage, but neither is a uniquely established cause here.

## Local artifacts

- `output/remote-session-replay-20261103/`: exact complete replay and stability.
- `output/edge-localization-final-20261103/`: original pixel patches, stock method
  comparisons, known-truth checks and independent image analysis.
- `output/edge-geometry-final-20261103/`: every corner's angular/native/rectified
  metrics, mapping sensitivities, model references and independent geometry review.
- `output/edge-final-root-20261103/`: full detector refits, independent SIFT check,
  latest passive live PNG, rejected proposals and investigation manifest.

The new proposals remain diagnostic files under ignored output directories.
Production behavior and remote state remain unchanged by this follow-up.

## Independent verification of these findings

The requested verification was performed from source commit `35fa522`. All
**92 original PNG hashes** matched the preserved remote snapshot. A fresh full
replay re-detected the originals, refitted all 76 training captures, and repeated
the leave-one-out stability calculation and all 16 saved checks. The resulting
model and every saved-failure metric **exactly reproduced** the previous replay:
stability passes at 0.468125 px; native geometry passes 16/16; complete checks
pass 10/16. Six edge checks remain failed.

A separate calculation used direct OpenCV `fisheye.stereoRectify` and
`fisheye.undistortPoints`, with the same specified perspective projection. It
agrees with the application's rectified differences to within **4.55e-13 px**.
Finite differences of the scalar epipolar constraint independently reproduce
the lower-right native-equivalent RMS values **0.620240 and 0.717896 px**, and
maximum vertical sensitivity **9.502709**. Thus the reported amplification is
real for this projection; agreement does not establish physical camera accuracy.
Re-detection also reproduces the two left-eye post-refinement shifts of
**1.585436 and 2.176818 px**, and their **96.3595%** squared-error contribution.

### Known geometry confirms that the extra refinement can be harmful

An additional ideal fisheye rendering uses the approximate problematic board
pose to define a *new virtual camera and perfectly planar target*. Its image
coordinates are known independently of fitting errors in the real capture.
The renderer intersects camera rays with the virtual board plane and samples
OpenCV's generated board, with explicit source/downsample pixel-centre offsets.
It does not estimate real-board flatness or real-image subpixel ground truth.

At 1.0 native-pixel Gaussian blur and fourfold supersampling, starting fixed
native3 refinement from **exact true coordinates** moves corner 1 by
**2.253693 px** and corner 6 by **1.730176 px**. The resulting RMS across all
24 corners is **0.581692 px**. Standard adaptive ChArUco on the same image has
**0.097802 px RMS** and **0.362161 px maximum**; the complete current detector
returns the larger errors. Increasing rendering supersampling from 4× to 8×
gives a **2.268742 px** maximum and **0.584799 px RMS**, supporting the conclusion
against renderer aliasing. The experiment also records blur levels 0.5, 1.3 and
1.6 pixels. This verifies the failure mechanism without assuming anything about
the physical support board. It does not make adaptive refinement universally
accurate; the earlier small blurred-board counterexamples remain valid.

The previously untested full refit using default adaptive refinement, without
the extra pass or tighter stopping criteria, was also evaluated on all 112
images. All 224 per-eye ID sets remain unchanged. Training RMS improves to
**0.224458 / 0.224831 / 0.290145 px**, but only **9/16 saved and 18/20 supported**
checks pass. This does not justify promoting that replacement either.

### Current passive capture and test results

Six new lossless frames, IDs **461853–461917**, were obtained by read-only GET
from the existing camera owner. All pass at the current supported-board position
under the corrected local model: median alignment error **0.315–0.406 px**, P95
**0.652–1.038 px**. They form one short burst at one position, not six independent
regional verification poses. The left-eye footprint remains approximately
`x=807–908, y=356–436`; none reaches the failed extreme-edge footprint. The user
explicitly deferred moving the board, so fresh extreme-edge verification remains
pending. No result was credited to the remote session.

The full automated suite passed **125 tests and two subtests**. That suite did
not previously cover this synthetic skewed-target failure; passing it is not
evidence that the unresolved edge problem is fixed. All new PNGs, headers,
replay results, direct numerical checks, renderer scripts and measurements are
preserved in `output/edge-verification-20261103/`. Production code is unchanged.
