# Pose, calibration and supplied-code investigation, 3 November 2026

**One additional software defect is fixed locally:** the fisheye board-pose
wrapper could stop before convergence when solving in normalized coordinates.
It now calls native `cv2.fisheye.solvePnP`. Complete supported-board checks improve
from **18/20 to 19/20**. The seven saved edge failures remain: **9/16** pass.
The calibration matrices and detected coordinates are unchanged by this fix.

The edge failures are not explained by a single bad pose. The newly failing
upper-left checks chiefly follow a change in the fitted intrinsics. The two
lower-right checks show a systematic regional mismatch, amplified by peripheral
rectification. Saved images do not uniquely identify lens-model inadequacy,
target-induced calibration bias, or real image-localization bias as its source.

Scope: immutable session `20261102_231714_262705`, 76 training images, all 16
saved checks, and 20 additional supported-board checks. Baseline code `3291ec1`;
earlier detector/model comparison `5b79fc0`. No acceptance limits, image points,
training membership or historical candidates were modified. The remote app was
not updated. New final calibration still requires fresh regional verification.

## Verified native pose fix

The old wrapper undistorted to normalized coordinates, then called iterative
`solvePnP` with identity intrinsics. That conversion is geometrically valid, but
the numerical iteration can terminate too early at this coordinate scale.

On the right-eye observations of `table_left`, holding the same normalized
least-squares objective, scaling coordinates and focal length together from 1
to 10, 100 or 470 reduces squared error from **3.176814e-5 to 2.924662e-5**.
The latter three agree. A tightly converged native LM refinement of the same
objective agrees too. Therefore the difference is not explained solely by the
slightly unequal horizontal and vertical focal lengths or by changed measurements.

OpenCV's [released fisheye PnP implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/fisheye.cpp)
undistorts with `P=K` and passes those pixel coordinates and K to native iterative
PnP. Production now delegates to that function. The inverse-convergence,
finite-pose and positive-depth checks remain. Pinhole handling is unchanged.
The installed package remains `opencv-contrib-python==5.0.0.93`; the
[latest official release](https://github.com/opencv/opencv/releases/tag/5.0.0)
was rechecked, and no dependency upgrade was made.

Verification before adoption:

| Controlled measurement | Old wrapper | Native fisheye PnP |
| --- | ---: | ---: |
| 7,200 synthetic trials: aggregate position error RMS | 1.755 mm | .994 mm |
| Same trials: aggregate rotation error RMS | .368 degrees | .319 degrees |
| Same trials: error against true projected corners RMS | .1243 px | .1150 px |
| Complete real saved checks | 9/16 | 9/16 |
| Complete real supported checks | 18/20 | 19/20 |
| `table_left`, right-to-left reprojection RMS | 1.0894 px | .9543 px |

The synthetic experiment uses 36 scenario poses, both eyes and 100 independent
Gaussian .2-pixel trials each. Its exact virtual geometry is known by construction;
the reported millimetres are **not a physical camera accuracy measurement**.
All trials and all held-out corners remain in the comparison. Some individual
real reprojection errors increase; aggregate mono and both transfer RMS metrics
improve for each real cohort, and no complete pass is lost. Native IPPE was also
tested but reduces saved passes to 7/16, so it was not adopted.

Two deterministic synthetic regressions, with full and partial boards, fail
before the patch: position RMS 3.32/4.15 mm. They pass after it at 1.57/1.40 mm
against an unchanged 2-mm experiment bound. The .11-pixel true-corner bound and
failed-inverse rejection also pass. These are controlled experiment requirements,
not new acceptance thresholds for real calibration.

## Why the edge regression follows the fitted model

Cross the old/current observations with old/current fitted models, with all
complete checks retained. This table uses the pre-pose-fix baseline to isolate
the earlier detector transition:

| Fitted model | Check measurements | Saved passes | Supported passes |
| --- | --- | ---: | ---: |
| Earlier | Earlier | 11/16 | 20/20 |
| Earlier | Native | 14/16 | 18/20 |
| Native | Earlier | 7/16 | 20/20 |
| Native | Native | 9/16 | 18/20 |

The exact same native measurements pass 14/16 under the earlier calibration and
9/16 under the new one. Four upper-left checks switch from pass to fail when
only the model changes. This isolates a fitted-parameter contribution, rather
than demonstrating worse validation-board poses or worse native check detections.
It does not prove the earlier parameters are physical ground truth.

Separating lens parameters and stereo alignment gives further evidence. Retaining
earlier left intrinsics, current right intrinsics and refitting stereo alignment
using all current retained training measurements restores 14/16 saved passes.
However, supported passes fall to 16/20 in that diagnostic. Keeping both current
intrinsics and merely restoring earlier stereo R/T leaves saved passes at 9/16.
These mixed models are diagnostic interventions, not promoted candidates.

Training-point rejection does not explain the result:

| Training measurements | Frozen exclusion mask | Saved passes | Supported passes |
| --- | --- | ---: | ---: |
| Earlier | Earlier | 14/16 | 18/20 |
| Earlier | Native | 14/16 | 18/20 |
| Earlier | None | 14/16 | 18/20 |
| Native | Earlier | 9/16 | 17/20 |
| Native | Native | 9/16 | 18/20 |
| Native | None | 10/16 | 17/20 |

All rows fit native OpenCV on all 76 training views and evaluate the same native
held-out coordinates at the same canonical focal scale. The matching-mask solves
reproduce their respective original matrices within 7e-11. Removing rejection
only rescues the borderline upper-right check and worsens supported performance.
No mask or model was chosen using these check scores.

The detector transition changes several difficult training corners by much more
than the small resulting intrinsic shift: maximum old/native displacement is
5.90 px in `93628ebe7fb5` and 3.83 px in `0b55f1091afd`, left eye. ID sets match.
This establishes that training measurements changed; without true physical
corner coordinates, it does not establish which individual measurement is right.

## Bad pose versus peripheral sensitivity

For each of the 16 saved poses, render an exact planar board through a known
virtual stereo camera, detect using current native ChArUco and run the unchanged
complete checks. **All 16 original-pose virtual renders pass.** This shows that
these poses can work with correct geometry and simple image formation. It does
not prove the real print is planar or reproduce the actual optical/ISP response.
Rendered ID counts are recorded; ideal rendering can recover more IDs than the
real image, so this is a controlled capability check, not identical noisy evidence.

Use the angle between the board normal and its viewing ray for incidence, rather
than calling the board's angle to the optical axis its viewing obliqueness:

| Failed check | Region | Incidence | Off-axis | Real median / P95 | Ideal-render median / P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `0dc10ab771c2` | Upper left | 42.1° | 55.4° | .645 / 2.271 | .060 / .324 |
| `637eaa3e7a52` | Upper left | 36.0° | 55.1° | .434 / 2.513 | .050 / .144 |
| `58d15ce6ed99` | Upper left | 36.3° | 54.5° | .306 / 2.268 | .049 / .134 |
| `380ee40ae412` | Upper left | 29.5° | 54.1° | .566 / 1.853 | .036 / .311 |
| `7ca4e32a3f7f` | Upper right | 18.0° | 56.2° | .511 / .934 | .057 / .114 |
| `c3b8c5d722c9` | Lower right | 37.9° | 62.2° | 1.104 / 3.284 | .055 / .304 |
| `4a99f9eec82d` | Lower right | 38.6° | 62.2° | 1.157 / 3.937 | .057 / .245 |

Angles are left-eye estimates conditional on the baseline model and planar board;
they are not independently measured physical poses. Failed boards have roughly
36–47-pixel adjacent-square spacing, rather than being tiny or almost edge-on.
Comparable upper-right poses also pass. The seven saved failures all pass the
native geometry gates, and their rectified errors do not depend on check-pose PnP.

Controlled .2-pixel independent noise, with exact calibration held fixed, gives
median trial P95 errors of **1.29–1.84 px** at these seven recorded edge poses.
Moving the virtual board center onto the optical axis while preserving distance
and incidence reduces these to **.51–.53 px**. Facing the board toward the camera
while keeping it at the edge is not consistently helpful: its expanded footprint
can move corners closer to the perspective horizon. These noise trials illustrate
sensitivity, not measured physical failure probabilities or a basis to relax gates.

All 76 leave-one-training-view-out fits succeeded. Omitting any one view fails
to repair `0dc`, `637`, `58d`, `c3b` or `4a9` under the rectification gates.
Only 2/76 fits repair `380`; 18/76 repair the borderline `7ca` median of .511 px.
This argues against one bad training pose as the main explanation. No omitted-view
fit was selected or installed.

Both lower-right checks have native-equivalent signed epipolar means of
**−.412/−.474 px**, with every common corner sharing the sign. Their points extend
up to **47 px beyond retained training coverage**. This systematic regional
offset persists despite the improved native detector and every single-view
omission; projection magnification makes it more visible. It remains distinct
from the pose-solver convergence defect fixed above.

The sole remaining supported failure, `supported-right-repeat_frame-132187`,
has median .577 px, P95 1.109 px and passing native geometry. Both eyes are well
inside training coverage. It fails with current measurements under either the
earlier or current model, while the earlier measurements pass under both. This
isolates a localization contribution to that threshold crossing, without proving
which detector is closer to physical truth. No custom correction was restored.

## Does the supplied older code help?

The directory `/home/pairlab/Downloads/camera_calib_charuco` was inspected
independently. It is useful as a comparison, but supplies no verified replacement:

- On the same known-geometry skewed-corner fixture, its stereo detector returns
  all 24 IDs at **.582 px RMS / 2.254 px maximum**, versus current native
  **.098 / .362 px**. Its extra corner refinement should not be restored.
- Its stereo loader ignores saved image dimensions, allowing mismatched intrinsic
  resolutions. Its board defaults also differ from this session's target.
- Its older single-camera branch manually constructs 54 marker geometries that
  differ by alternating ±30 mm from its own OpenCV board. It can also return 88
  model-predicted chess corners on an entirely blank gray image. These defects
  are not active in its newer direct-ChArUco stereo branch.
- Its verification uses marker centers, excludes out-of-viewport points and
  checks P95 only. Applied to the current model, its old native viewport scales
  vertical errors by .2816 with identical rectification rotations. A smaller
  score or PASS there does not demonstrate better full-field alignment.

OpenCV's [ChArUco tutorial](https://docs.opencv.org/4.13.0/df/d4a/tutorial_charuco_detection.html)
describes native interpolation/refinement and cautions against marker refinement
for homography-based interpolation. Current detection follows that guidance.
No code from the supplied folder was installed or modified.

## Artifacts and reproduction

`output/pose-vs-code-20261103/` contains:

- `per-case.json`, residual images and `edge-fit-and-pose-comparison.png/.svg`.
- `crossed-observations-models.json`, `fit-components.json`,
  `frozen-mask-comparison.json`, `training-detector-shifts.json`.
- `pose-counterfactual.json`, rendered images, `leave-one-out-checks.json`.
- `native-pose-comparison.json`, `native-pose-benchmark.json`,
  `pose-regression-before.log`, `tests-after.log`, `final-native-pose-replay.json`.
- `provided-code-review/report.md`, source hashes and executable reproductions.
- `manifest.json` with baseline/current source and input/artifact hashes.

Pre-fix diagnostic scripts use baseline `3291ec1`; run them from that checkout
with the corresponding preserved artifacts. Do not overwrite historical results
while rerunning on the changed pose implementation. The final replay refits all
76 training observations and verifies zero change in every calibration matrix,
then evaluates all 36 complete checks with the new pose function. Regression
tests run in the locked environment with `uv run pytest`: **133 pass, two subtests
pass, and eight existing expected detector failures remain**. Changed Python
passes Ruff and whitespace checks. No generated data is committed.
