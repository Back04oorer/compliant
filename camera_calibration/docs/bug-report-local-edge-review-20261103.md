# Local edge-verification recovery and physical-cause investigation

**Later correction:** the [native corner audit](native-corner-refinement-audit-20261103.md)
establishes and fixes a custom detector bias on small blurred targets. The older
results below remain valid historical measurements, not evidence of board warp.

Incident and investigation date: 3 November 2026, Australia/Sydney (AEDT, UTC+11).
Source session: `20261102_231714_262705` on `pairlab@D03509064`, under
`~/Desktop/camera_calibration-main/sessions/`. Local checkout:
`/home/pairlab/Desktop/camera_calibration`, starting commit `7be1357`.

The local recovery/display defects are fixed. The measured edge-alignment failures
remain failed evidence. No physical cause is uniquely established and no experimental
calibration correction is deployed. Source sessions, cameras and remote code were
not modified by this local investigation.

The [subsequent isolation and table-supported observation](edge-alignment-followup-20261103.md)
adds evidence against treating board warp as established: an experimental stereo
refit improves the six old checks, but fails a new supported-board view and remains
undeployed.

## Scope and latest remote report

The remote `docs/bug-report-edge-verification-progress.md`, last modified at
00:28 AEDT, describes the same repeated rectification-only refinement loop and
misleading capture-hold feedback covered by this fix. Its additional elapsed-time
display is already covered locally by worker-stage, completed-check and elapsed-time
reporting. The local implementation retains that detailed calculation progress.
The report explicitly leaves physical edge alignment unresolved; this investigation
adds independent image and numerical experiments on that question.

Earlier remote reports were `bug-report-calibration-blas-threading.md` and
`unresolved-calibration-stability.md`. The latter's 67-view cutoff predates the
70-view stability pass and the subsequent edge-verification failures.

## Independent reproduction

All numerical comparisons used saved original sensor coordinates, explicit fisheye
models and the saved 7×5, 38/30 mm, modern AprilTag 25h9 board. No validation corners
were filtered. The two influential training images and two failed check images were
inspected with saved-corner overlays and re-detected in the local locked environment;
all four returned identical saved IDs and coordinates in both eyes. This establishes
reproducibility, not independent physical correctness of every subpixel estimate.

Local runtime was Python 3.12.13, NumPy 2.5.3 and OpenCV 5.0.0 on D04509064.

| Candidate | Training views | Stability worst shift | Local full-fit time |
|---|---:|---:|---:|
| `1054c2f0c1ed` | 30 | 0.860293 px, fail | 6.56 s with initially 24-thread BLAS pools |
| `fbdc5c46e1ce` | 35 | 0.816971 px, fail | 8.99 s |
| `a2a86654ad53` | 38 | 1.099845 px, fail | 10.73 s |
| `22a62adee747` | 76 | 0.473810 px, pass | 75.24 s |

These are individual timings, not a controlled benchmark distribution. The 35/38/76
fits reproduced saved matrices and diagnostic values exactly in the measured runs;
the 30-view differences were floating-point roundoff with unchanged removed IDs,
pair membership and decisions. The BLAS decorator limited both loaded pools to one
thread and restored 24 afterward, including restoration after a deliberate failure
under an outer two-thread limit. The slowdown fix is already present locally.

The earlier stability deterioration also persists on a **fixed 35-view ray domain**:
omitting `ee062cc315f2` after adding it as view 36 changes left predictions by
1.13256 px P95; at 38 views the corresponding value is 1.10068 px. Omitting the other
two new views produces only 0.12964 and 0.08497 px left P95 at 38 views. This rules out
changing evaluation coverage as the sole explanation. The influential view is a
larger, tilted observation, not an established faulty capture. No numerical repair
or automatic image exclusion follows from this influence diagnostic.

### Locate the later failures

The 70-view stability pass was candidate `f19ad1cc6cfc`, created at
2026-11-02 13:06:37.146505 UTC / November 3 00:06:37.146505 AEDT.
The upper-left repeat was captured at 13:11:04.023458 UTC / 00:11:04.023458 AEDT.
The 76-view investigation snapshot was created at 13:15:20.755584 UTC /
00:15:20.755584 AEDT, with 76 training and 16 validation captures then present.

| Capture / frozen candidate | Native stereo RMS L→R / R→L | Rectified median / P95 | Visible / all shared corners |
|---|---:|---:|---:|
| `58d15ce6ed99` / `55abcdf3abe2` (72 views) | 0.494686 / 0.493685 px | 0.440074 / **3.045275 px** | 7 / 21 |
| `4a99f9eec82d` / `a92556e6336c` (74 views) | 0.900770 / 0.627765 px | **1.443274 / 4.655759 px** | 6 / 22 |

Both pass the native-camera RMS checks and fail full-field rectification. The
upper-left visible-output P95 is only 0.611087 px, explaining a better-looking
cropped preview. Under the 76-view model, the same upper-left/lower-right P95 values
remain 2.881/4.196 px; more training has not eliminated the failure.

## What the rectified check means

Rectification maps corresponding points onto common horizontal epipolar lines for
stereo matching. Its pixel scale is defined by the output projection, so it is not
interchangeable with native-camera error. See [OpenCV stereo rectification](https://docs.opencv.org/5.0/main_modules/stereo.html).

The existing policy requires native per-eye and bidirectional stereo RMS <1 px,
canonical full-field rectified median <0.5 px and P95 <2 px, stability ≤0.5 px, and
fresh regional placement/measurement checks. The rectified budgets are application
choices, not universal OpenCV requirements or physical-depth guarantees.

Commit `019d6f5` had treated rectified errors as diagnostics; `14eea48` promoted
canonical full-field errors to acceptance gates and automatic refinement triggers.
Canonical reconstruction prevents preview zoom from changing acceptance, but does
not establish that every downstream depth application needs the same error budget.
This fix preserves those limits and separates the quality results explicitly.

## Confirmed defects and correction

Repeated rectification-only failures previously triggered another fit even though
additional training was not a demonstrated remedy. Every fit correctly required
fresh checks, which repeatedly removed progress credit. Now a stable fit with only
repeated rectification issues pauses in `needs_attention`. Every active failure and
both successive attempts are considered; a geometry, placement or measurement
problem cannot be hidden by the first rectification failure in the list.

The candidate, failed observations and passed regions are retained. **Retry this
region** resumes the same candidate and waits for a new capture before reassessing.
**Collect targeted training** explicitly starts a new round; all nine fresh checks
remain required afterward. Reopening reconstructs review from saved evidence.

`geometry_status` and `rectification_status` are additive report fields with values
`pending`, `passed`, or `failed`. Native geometry includes training residuals and
stability; each status requires valid current evidence in all nine regions to pass.
Historical/replaced checks do not qualify a new fit. Overall acceptance, session
version 3, thresholds, candidate artifacts and numerical fitting remain unchanged.
Older reports receive derived presentation fields without rewriting old artifacts.

Chrome independently reproduced the UI defect at 1280×720: the 5-pixel hold track
was at approximately y=1112 and the UI said “capturing” with a zero-width fill.
Capture hold now appears below the movement heading/instruction, ahead of the long
panels, with a 12-pixel track, explicit percentage and accessible progress values.
Eligibility means “Waiting for steady board”; positive elapsed hold means “Holding
steady”; a saved capture is reported afterward. Fitting shows its separate calculation
bar. Review exposes explicit recovery controls near the top of the page.

## Physical-cause evidence

Two independent read-only analysis tasks examined images and numerical residuals.
The host checked their methods, recalculated aggregate RMS values, and verified the
experimental models' lower-right rectification values using the locked production
projection functions. Both tasks completed; neither changed source, sessions or cameras.

### Images and repeatability

The target is paper on handled corrugated cardboard with folds/flaps. Flex is a
credible mechanism but **visible fisheye curvature does not measure board warping**.
The printed surface generally appears flush; no gross occlusion explains the worst
corner. The left image is softer, but sharpness alone does not track the error.
Descriptive edge-profile widths were roughly 2.37/1.54 px left/right in the near
training view and 1.79/1.54 px in the second lower-right failure. These profile fits
include interpolation and are not optical PSF measurements.

Repeated views move only a few pixels and corresponding-corner homographies fit
with 0.18–0.29 px native RMS. Lower-right signed rectification discrepancies correlate
at 0.923 across matching corners; all 22 matched corners have the same positive sign
in both captures. This is more consistent with repeatable regional bias than a
single gross detection error; it does not uniquely distinguish optics, target,
localization or temporal effects.

Larger image-axis corner-refinement windows can move individual estimates by up
to 3.75 px as nearby marker ink enters the window. This shows estimator sensitivity,
not that the larger-window answer is correct. No detector change was made.

### Magnification is real, but not a second established bug

Finite differences of rectified y with respect to native x/y show maximum gains
of about 5.1× in the upper-left failure and 9.19× at the lower-right edge. At
lower-right corner 23, a 6.22 px rectified discrepancy corresponds to approximately
0.52 px minimum combined native-coordinate correction in a local linearization;
the repeat gives 7.03 px / 0.59 px. These are diagnostic units, not replacement
acceptance values. They explain why visually subtle discrepancies can produce a
large rectified failure. Cropping or reducing projection scale does not correct
camera geometry.

### Training-only target-shape experiment

A diagnostic joint fit compared a planar board with a preselected four-parameter
alternative: relative x/y print scale and quadratic z bow. Both fit fisheye
intrinsics, rigid camera transform and per-view board poses from the same 74 training
views and original training-only removal masks. Six saved checks were evaluated
afterward, never used to fit parameters. Numerical board coordinates came from
the packaged board object's OpenCV geometry.

| Diagnostic quantity | Joint planar fit | Joint fit allowing target shape |
|---|---:|---:|
| Training native RMS | 0.286370 px | 0.239744 px |
| Validation mono RMS L / R | 0.283742 / 0.279828 px | 0.223445 / 0.205015 px |
| Validation cross-camera RMS L / R | 0.388230 / 0.412526 px | 0.290999 / 0.292950 px |
| Lower-right P95, first check | 2.841633 px | **3.314780 px** |
| Lower-right P95, repeat | 3.042100 px | **2.723260 px** |

Validation RMS here is equal-view root-mean-square aggregation. These exploratory
pose estimates minimize native-pixel error; production uses its existing
normalized-coordinate PnP. Compare the two diagnostic columns to each other, not
as a claim that target shape alone explains every difference from production.

The fitted hypothesis implies −0.111% relative x-axis scale and approximately
0.845 mm peak-to-peak bow over observed corners. These are **fitted parameters, not
physical measurements**. Internal even/odd and early/late splits gave similarly
directed improvements, but reuse full-training initialization and exclusion masks;
they are not additional independent verification. The shape fit reached its
80-evaluation cap despite nearly stable cost. Intrinsics, lens-model mismatch,
corner bias and target geometry remain coupled.

The diagnostic used existing system Python, NumPy 1.26.4, OpenCV 4.6.0 and SciPy
1.11.4 without installing dependencies. The board coordinates were exported by the
locked OpenCV 5.0.0 environment. Host verification accepted the resulting matrices
with the production model checks and reproduced the rectified values above to
better than 1e-8 px. Production dependencies and fitter were not changed.

The experiment supports investigating target geometry; it does not identify the
cause or supply a safe correction. Both lower-right checks still fail, and one
tail worsens. The last 72→74-view rig estimates differ by only 0.0181 mm translation
and about 0.00367° rotation, so a sudden rig jump is not established either.

### Physical test needed to resolve the cause

1. Measure the **printed face** across both axes and diagonals using a straightedge
   and feeler/height gauge under the same support and hand loading as capture.
   Include paper lift; measure printed spacing in both axes. The fitted bow above
   is not a substitute for this measurement.
2. Clamp a verified rigid flat target. With unchanged camera settings and frozen
   calibration, collect stationary repeated frames at centre and failing edges,
   then rotate the target 90°/180° while keeping distance, centre and tilt comparable.
   A second independently flat target strengthens the comparison.
3. Compare residuals in target and sensor coordinates. Target-fixed bias rotates
   with the board; sensor-fixed bias remains tied to image position. Static versus
   moving repetitions can test motion/synchronization sensitivity.
4. If target error is measured, replace/flatten it and acquire new training and
   fresh verification. If sensor-fixed bias remains, investigate optics/model and
   localization with the same independent evidence. Do not tune against failed
   checks until they pass or reinterpret them as fresh validation.

The saved single frames cannot establish shutter synchronization, rolling-shutter
deformation, physical target flatness or independent depth accuracy.

## Validation and artifacts

The full locked Python suite passed **122 tests plus two subtests**; one existing
Starlette/HTTPX deprecation warning remains. Frontend tests passed **14 checks**.
Ruff and diff whitespace checks passed. New recorded regressions cover 35/38-view
stability, unchanged training removals, upper-left/lower-right review, preservation,
reopen, explicit retry/training, mixed failures, separate status aggregation, and
preview projection independence. A threading test checks restoration on failure.

Headless Chrome tested zero/55%/reset hold, review and fitting at 1280×720,
1440×900 and 390×844, with no JavaScript errors. Controls and hold stayed inside
the viewport. The retry button sent the existing resume action with workspace ID.
These were intercepted state fixtures, not a live hardware completion test.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --locked pytest -q
node --test tests/*.mjs
uv run --locked ruff check stereo_calibration/controller.py \
  stereo_calibration/readiness.py stereo_calibration/session.py \
  stereo_calibration/verification.py tests/test_edge_review.py tests/test_fit_progress.py
```

The committed numeric fixture is `tests/data/recorded_edge_verification.json`.
Full physical scripts/results, native images and corner montages are archived
locally under `output/physical-investigation-20261103/` (excluded from Git).
`archive.json` records original paths and fixture identity; scripts retain their
original input paths. Browser checks/screenshots are under
`/tmp/calibration-local-review-20261103/`. A complete session with all original
images remains on the remote host. No remote restart or deployment was performed.
