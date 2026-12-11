# Guided edge recordings, 3 November 2026

The four completed holds reproduce a persistent edge mismatch: **0/40 spaced
samples pass**, including both orientations at both edges. A single bad pose or
momentary tracking failure does not explain this result. The frozen calibration
is not qualified for these edges. The physical source of its regional bias is
still unresolved; these recordings do not prove a bent board or defective lens.

## Evidence and preservation

The user confirmed unchanged relative camera mounting, focus and capture mode.
On `pairlab@D03509064`, the run is
`sessions/20261102_231714_262705-reprocessed/diagnostics/runs/20261103_195218_518706`.
It contains 2,110 readings and 2,110 original PNGs (4,065,459,092 image bytes),
with no recorded capture/processing errors. Begin was at 08:54:38 UTC and the
fourth hold completed at 08:59:15 UTC. All four completion events contain ten
samples spaced across approximately five seconds after settling. Accuracy was
not a condition for selecting or saving a sample.

Frozen candidate `3b64dc708343` and its matrices are unchanged. Derived session
manifest SHA256 is
`570d4d16337970f30b92c937a34e97a54e17494b3b46964f2e1e7f0b6999642f`;
original session manifest SHA256 is
`c6dcd1ebe17193494b7a0a9824973638e00af02443300db5731417fced43214d`.
No new training or verification captures were added; fresh passed regions remain
empty. Recordings and experiments do not overwrite historical candidates.

## Results against the frozen calibration

Each number below is the median across the ten selected frames of that frame's
full-field statistic. Limits remain median <0.50 px, P95 <2.00 px, plus all native
geometry gates. Corners outside the preview are retained.

| Hold | Median error (px) | P95 error (px) | Native geometry passes | Complete passes |
| --- | ---: | ---: | ---: | ---: |
| Upper left, initial | 1.340 | 4.051 | 6/10 | 0/10 |
| Upper left, rotated | 1.092 | 3.035 | 9/10 | 0/10 |
| Lower right, initial | 1.218 | 2.656 | 10/10 | 0/10 |
| Lower right, rotated | 1.229 | 2.385 | 10/10 | 0/10 |

All 183 processed frames between each hold's first and last selected sample also
fail. These are correlated repeated measurements, not 183 independent poses.
The rotated pairs change in-plane orientation by approximately 82.2° and 91.8°;
estimated board-normal changes are 3.2° and 7.9°. These estimates depend on the
frozen model and are not external pose measurements. Both pairs cover their
intended failing image region, although rotating a rectangular board changes its
exact footprint.

Native-equivalent signed epipolar means remain approximately −0.55 to −0.62 px
across the four holds. Within-corner temporal standard deviations are only about
0.12–0.13 px. There is small remaining image motion (typical processed-frame
displacement 0.34–0.41 px), so the run must not be described as perfectly static
or proof of hardware synchronization. Nevertheless, repeatable directional bias
is much larger than this measured temporal residual variation. The lower-right
error is essentially unchanged after rotation. Less peripheral initial footage
passes, consistent with the earlier centre controls.

Offline re-detection of one original PNG per hold gives exactly the logged IDs
and coordinates in both eyes (maximum coordinate difference 0 px). This checks
recording/detector reproducibility, not subpixel truth. Images show hands still
supporting the board; target flatness was not independently measured.

## A flat board can fail this check

The remaining rectified alignment failure does **not** establish that the board
being held is bent. `validation.rectified_errors` takes only corresponding image
points and the frozen camera model. It does not use board dimensions, a board
plane, or a fitted board pose. Correct stereo geometry aligns corresponding
points on a general static 3D surface, not only on a plane
([OpenCV stereo rectification](https://docs.opencv.org/5.0/main_modules/stereo.html)).

A direct numerical check uses virtual cameras with the frozen parameters as exact
truth at all 40 recorded estimated placements. Both a planar target and one with
an intentionally large 18.49 mm depth variation align to within 1.22e-11 px in all
80 trials. The experiment bypasses image detection and does not measure real
board flatness. It demonstrates that non-planarity alone does not directly break
the failed correspondence check. An incorrect planar assumption during the
**earlier training fit** could bias camera parameters, but that is a separate,
unproven hypothesis; a flat board held now would not repair biased parameters.

The error also exists inside the common displayed viewport: typical medians for
the four holds are 0.621, 0.590, 0.791 and 0.646 px, still above 0.50 px. These
small subsets contain only 5–8 corners and do not replace the full-field test.
The failure is therefore not explained solely by off-screen extrapolation.

The established finding is a repeatable disagreement between the camera model
and measured correspondences. Calling that the unique underlying root cause
would overstate the evidence. Lens-model adequacy, measurement bias and capture
effects have not been uniquely separated. The present evidence does not justify
blaming or replacing the user's board.

## Software experiments and proposed correction

The earlier calibration also fails all 40 new samples. Its lower-right medians
are about 1.50 px, worse than the current 1.22 px. Rolling back because the earlier
fit passed more old checks would therefore be misleading.

An isolated diagnostic prototype jointly refined the two fisheye intrinsic
models, stereo transform and per-view poses using **only the original 76 training
views**, with the existing per-eye exclusion masks and unequal point sets. All
new recordings remained held out. The synthetic known-geometry check, including
unequal partial boards, recovered exact projections to approximately 1e-13 px.
The real optimization converged in six evaluations: combined training point RMS
decreased from 0.3574 to 0.2514 px. This combined objective is not the separately
fitted mono RMS reported by production.

| New held-out hold | Joint-fit median (px) | Joint-fit P95 (px) | Complete passes |
| --- | ---: | ---: | ---: |
| Upper left, initial | 0.950 | 2.499 | 0/10 |
| Upper left, rotated | 0.773 | 2.241 | 0/10 |
| Lower right, initial | 0.718 | 1.843 | 0/10 |
| Lower right, rotated | 0.692 | 1.557 | 0/10 |

Comparisons retain the frozen candidate's focal scale so zooming out cannot
create an apparent improvement. Joint refinement reduces the bias but does not
repair the failed median requirement. It is not deployed, added as a dependency,
or installed as a candidate. The existing independent-intrinsics/native stereo
fit is not demonstrated to contain an arithmetic defect by this experiment.
OpenCV's documented multiview global stage refines extrinsics and target poses;
it is not a general joint intrinsic-refinement replacement
([official implementation tutorial](https://github.com/opencv/opencv/blob/5.x/doc/tutorials/calib3d/camera_multiview_calibration/multiview_calibration.markdown)).

The established software localization and pose-solver fixes are documented in
[the native transition](native-opencv-transition-20261103.md) and
[the pose investigation](pose-versus-code-investigation-20261103.md). The new
recordings establish that those fixes do not eliminate the regional mismatch.
Perspective rectification magnifies it; changing projection or relaxing limits
would not repair the underlying disagreement.

A controlled new calibration with an independently checked flat target is a
possible experiment to isolate training-target bias, **not an established fix or
a requirement to replace this board**. The earlier recommendation to make that
the next corrective step was premature. Camera-model and image-measurement error
must remain explicit competing hypotheses, and the new diagnostic poses must
remain held out. Any promoted candidate must pass fresh checks in all nine
regions. Repeatedly recapturing the same validation pose or silently fitting to
these diagnostics is not a supported fix. No additional repeated edge holds are
needed to establish the present failure; a specific discriminating experiment is
needed before requesting further physical evidence.

## Reproduction artifacts

`output/edge-guided-review-20261103/` contains `readings.jsonl`, `metrics.json`,
`holds.json`, `hold-checks.json`, `verification.json`, four original hold PNGs,
`timeline.png`, and the analysis scripts. `joint-refinement.json` and
`joint-refinement-refined.log` contain the converged training-only experiment;
the preceding limited run is retained separately. These generated artifacts are
excluded from Git. The original 2,110-frame recording remains on D03509064.
`shape_independence.py` and `shape-independence.json` record the additional
planar/non-planar correspondence experiment.
