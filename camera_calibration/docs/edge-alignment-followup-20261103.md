# Edge alignment: further isolation and a new table-supported observation

**Later evidence:** the [native corner audit](native-corner-refinement-audit-20261103.md)
reproduces a custom detector defect with known pixel ground truth and corrects it
locally. The measurements below remain historical evidence from the original
detector; they do not establish a physical board or camera defect.

Follow-up on 3 November 2026 to
[the initial investigation](bug-report-local-edge-review-20261103.md).
The user reports a rigid backing and a verified 100 mm printed scale. Those are
positive evidence; board warping has not been demonstrated. This investigation
does not identify a unique physical defect or deploy a new numerical fitter.

## New physical observation

At 01:24 AEDT, the existing remote camera server supplied lossless native stereo
frame **101913** through its read-only `/api/live.png` endpoint. The user had placed
the backed paper on the table. The sheet appears flush against the cardboard and
the supported board appears approximately flat. No obvious bow or lifted paper
is visible. The surrounding table edge is strongly curved by the fisheye view;
curved image lines alone cannot establish physical bending.

This overhead observation cannot measure submillimetre gaps or certify the table
as a reference plane. It also cannot establish the shape while the board was held
in earlier captures. No camera was reopened, capture command sent, or session
observation appended. The local diagnostic image and HTTP metadata are retained.

The full production detector found all 24 shared chess corners, directly on the
native image, with roughly 25 pixels per square. This new observation was not
available during the exploratory fitting described below.

| Model on this new observation | Native L→R / R→L RMS | Rectified median / P95 | Per-view result |
|---|---:|---:|---|
| Active 76-view `22a62adee747` | 0.713 / 0.713 px | 0.241 / 0.874 px | Pass |
| Original 74-view `a92556e6336c` | 0.693 / 0.690 px | 0.242 / 0.868 px | Pass |
| Experimental 74-view staged fit | **1.092 / 1.073 px** | 0.264 / 0.828 px | **Fail** |

This rejects promotion of the experimental adjustment based on its six older
regression checks. Passing this new central/upper-central view does not verify
the previously failing edges, physical flatness, or all nine regions.

## What was isolated numerically

### Projection implementation and ordinary scale

For all six saved checks, the production rectifier agrees with direct OpenCV
fisheye point rectification to less than **5e-13 px**. Undistort/project round trips
are below 4e-13 px. Synthetic correspondences projected through the frozen model
rectify to less than **9e-11 px** vertical discrepancy, including the failing edge
positions. These checks support the coordinate/projection implementation; they
do not verify that the fitted camera model describes the physical cameras.

A simultaneous 1% scaling of object positions and camera translation changes
projected pixels by less than 3e-13 px. Thus a uniform target-scale error alone
cannot account for the observed vertical misalignment. The user's 100 mm check
is relevant to metric scale; it does not contradict the numerical findings.

The lower-right observations include rectified ray angles reaching about 76.5°.
The large perspective magnification is real, rather than an arithmetic error.

### The planar optimizer reaches its intended solution

An independent SciPy joint fit held intrinsics fixed and optimized the stereo
transform and every training board pose against native-pixel residuals. It used
the original training corner exclusions and the original rule requiring at least
12 noncollinear common corners per stereo pair.

It reproduces the OpenCV `registerCameras` result: joint native RMS is approximately
**0.334162883 px**, with negligible transform changes. Both the primary analysis
and an independent agent obtained this result. A loose stopping tolerance or
ordinary local convergence failure is not supported by this experiment.

OpenCV's documented camera-registration objective minimizes reprojection error
against the supplied object geometry. That differs from fitting only pairwise
epipolar alignment. See [OpenCV camera calibration](https://docs.opencv.org/5.0/main_modules/calib.html).

### Board-independent alignment reveals a different preferred transform

With the 74-view intrinsics frozen, fit rotation and translation direction using
only matched training pixels and their bearing rays. No board coordinates, board
planarity, board poses, or validation measurements enter this objective. The
residual is the epipolar scalar normalized by its sensor-pixel derivatives;
its native-pixel-equivalent units are diagnostic, not replacements for the
production thresholds.

Applying the original stereo-pair eligibility rule leaves **73 pairs and 1,682
correspondences**; one pair has only 11 common retained corners. The fitted
rotation changes by about **0.103°**. At a fixed baseline norm, translation changes
approximately [0.0004, 0.0361, 0.1098] mm. Held-out epipolar RMS falls from about
0.421 to 0.167 native-pixel-equivalent units.

The fixed-baseline result passes all six saved per-view checks, but native stereo
errors reach 0.997 and 0.999 px. Since epipolar alignment cannot determine baseline
length, a second training-only stage fits a positive baseline scale and all board
poses against the native planar objective. This gives **58.9842 mm**, compared
with the original 59.5324 mm. This is an estimate from the board, not an independent
measurement of the camera baseline. Its joint training RMS increases to 0.364312 px.

The following comparisons use the same frozen 74-view intrinsics, original native
points, unchanged thresholds, and all validation corners. Six saved checks were
evaluated after fitting; none was fitted or filtered.

| Saved check | Original median / P95 | Staged-fit median / P95 | Staged-fit L→R / R→L RMS |
|---|---:|---:|---:|
| Centre `d9c8e995c556` | 0.144 / 0.416 | 0.134 / 0.319 | 0.396 / 0.442 |
| Upper left `637eaa3e7a52` | 0.472 / 1.982 | 0.188 / 1.126 | 0.364 / 0.451 |
| Upper left `58d15ce6ed99` | 0.431 / 2.996 | 0.273 / 1.722 | 0.343 / 0.331 |
| Centre `6a00bcb5dbed` | 0.126 / 0.406 | 0.123 / 0.333 | 0.303 / 0.264 |
| Lower right `c3b8c5d722c9` | 1.297 / 4.871 | 0.290 / 0.741 | 0.516 / 0.382 |
| Lower right `4a99f9eec82d` | 1.443 / 4.656 | 0.283 / 1.015 | 0.558 / 0.381 |

All entries are pixels. All six per-view checks pass under the staged fit, but
they cover only three regions and have already been repeatedly examined. This is
regression evidence, not fresh nine-region qualification. Conditional even/odd
and chronological training splits also show remaining sensitivity; some lose
vertical or native checks. Their intrinsics and exclusion masks came from the
full original fit, so they are not independent full-pipeline cross-validation.
The new table-supported frame above supplies a concrete additional failure.

The evidence isolates a disagreement between the planar reprojection objective
and the measured stereo correspondences under the current model. It does **not**
uniquely establish a physically wrong camera rotation, target warp, optical
distortion, synchronization error, or detector bias. A changed transform can
compensate for errors elsewhere in the model.

## Independent image and alternative-model checks

A separate agent fitted the original grayscale pixels around checker crossings
to an ideal blurred crossing, allowing location, contrast and blur to vary. The
fits used no camera model or stereo residual. Preselected support and isotropic/
anisotropic blur variants leave the worst lower-right corner at roughly **6–7
rectified pixels** discrepancy. Whole-view lower-right RMS increases slightly.
Upper-left errors improve modestly, so localization contributes there, but a
simple corner-localization-only explanation of the lower-right failure is not
supported. Undersampling, marker blur and unknown image processing limit this
independent estimator; it is not pixel ground truth.

Standard pinhole and rational models were also fitted to exactly the original
retained training points. Both fail the production model-validity check near
the image boundary; neither supplies a usable correction. Cross-family disparity
comparisons used the original focal scale to avoid confusing viewport scale with
accuracy. These unsuccessful fits do not rule out every alternative optical model.

## Supported-board position and rotation experiment

The user subsequently moved the backed paper across the table and rotated it.
All measurements below use the unchanged active 76-view model `22a62adee747`,
native pixels and original thresholds. These passive diagnostic frames were not
appended to the calibration session or used to refit anything.

The first supported left-side placement (frame 117088) fails the native stereo
check at 1.280/1.245 px L→R/R→L; rectified median/P95 are 0.438/1.636 px. An
upper-right placement had only 11 shared corners and was recorded as an unusable
measurement, not a pass. The later supported right-side position has its pattern
centre at approximately (0.676, 0.583) in the left image. This is a useful failing
position even though it does not reach the guided lower-right centre (0.8, 0.8).

Six successive frames were recorded at each supported right-side orientation:

| Placement / frame IDs | Pass count | Rectified median range | Rectified P95 range | R→L RMS range |
|---|---:|---:|---:|---:|
| Original, 132187–132252 | 0/6 | 0.791–0.959 | 1.346–1.905 | 1.033–1.104 |
| Quarter-turn, 142422–142486 | 1/6 | 0.467–0.596 | 1.345–1.907 | 0.919–1.046 |
| Half-turn, 150284–150347 | 0/6 | 0.802–1.150 | 1.936–2.380 | 1.210–1.298 |

Errors are pixels. Every original/quarter-turn frame has all 24 shared corners.
Five half-turn frames have 24; frame 150310 has 22. All observed corners remain in
each production check. The mean per-eye native RMS remains larger in the left
image: original 0.846/0.404 px, quarter-turn 0.884/0.414 px, half-turn 0.884/0.403 px.
These stationary supported placements show that hand movement is not necessary
to reproduce the failure; they do not certify physical flatness or identify its
origin.

The measured image rotations are approximately 92.2° and 175.9°. Relative to the
original placement, the half-turn centre moved 3.8 native pixels left and 25.8
pixels upward; footprint scale changed about 1%. It is therefore not a perfectly
controlled same-position rotation.

For each printed corner, average its **signed** rectified discrepancy over the
available frames. Select nearby before/after locations using only native image
coordinates and a one-to-one nearest-pair rule. At a 12-pixel cutoff there are
18 pairs, all actually within 8 pixels in the left eye and 7.11 in the right.
The half-turn discrepancies correlate **0.812** at these nearby image positions,
with 0.458 px RMS difference. For the same 18 after-rotation corners matched by
printed ID instead, correlation is only **0.184**, with 0.903 px RMS difference.

An independent read-only review recomputed all 18 frames' median/P95 values and
checked corner-ID ordering. The result survives proximity cutoffs, matching in
either eye, excluding incompletely observed corner IDs, and splitting the six
frames into halves. Left-image cutoffs of 4/5/6/8 pixels give 9/14/16/18 pairs and
correlations 0.896/0.787/0.832/0.812. No corner was excluded from an acceptance check;
these subsets are solely for the correspondence diagnostic.

This favors an **image-location or edge-orientation association over a simple
scalar error fixed to printed IDs**. It does not prove that the paper is perfect
or uniquely distinguish lens calibration, optical/image-processing effects and
corner localization. Physical defects can project differently after rotation;
quarter-turn image-location matching does not show the same correlation, the
placements differ, and six frames at one placement are not six independent
physical repetitions. Historical target error could also bias the fitted camera
model. The left camera's calibration and localization deserve further attention;
the current experiment is not grounds for declaring a specific hardware defect.

The residual map `output/edge-cause-followup-20261103/supported-rotation-residuals.png`
shows all three placements in native image coordinates, with printed IDs and a
common signed-error colour scale.

Independent physical metrology remains necessary for claims of submillimetre
flatness or metric depth accuracy. No experimental fitter, detector, threshold,
or candidate was installed by this follow-up.

## Reproduction and provenance

Primary artifacts are in `output/edge-cause-followup-20261103/` (Git-ignored):

- `check_rectification.py` and `rectification_check.json`;
- `compare_lens_models.py` and `lens_comparison.json`;
- `compare_stereo_objective.py` and `stereo_objective.json`;
- `recover_baseline.py` and `baseline_recovery.json`;
- `verify_experimental_transforms.py` and `host_transform_verification.json`;
- `live-flatness.png`, HTTP metadata, `check_live_board.py`, `live-board-check.json`;
- `supported-position-*-analysis.json`, with the intermediate placement results;
- `supported-right-repeat/`, `supported-right-rotated/`, and
  `supported-right-halfturn/`, with native images, metadata and measurements;
- `compare_supported_halfturn.py`, `supported-halfturn-comparison.json`, and
  `plot_supported_rotation.py`, with rotation comparisons and the residual map;
- `epipolar/`, containing the independent agent's scripts, results and report;
- `archive.json`, recording artifact hashes. Scripts retain their original paths.

Pixel-localization artifacts are in
`output/physical-investigation-20261103/corner-localization/`.
Production-path checks used locked Python 3.12.13, OpenCV 5.0.0 and NumPy 2.5.3.
Independent optimization used installed system NumPy 1.26.4, OpenCV 4.6.0 and
SciPy 1.11.4. No dependency installation was performed. The primary agent checked
the subordinate methods and independently reproduced the model transfer in the
locked environment; both bounded analysis agents completed.
