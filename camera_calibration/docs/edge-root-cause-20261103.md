# Edge failure root cause, 3 November 2026

**Final status (4 November 2026).** Calibration `1ef76af8ff80` (97 training views, joint
refinement, policy v4 equal-angle) passed fresh checks in all nine regions on the first
attempt, and every far corner is stable (no single view moves its alignment by more than
0.31 px). Held-out 3 November edge holds: 39/40 frames pass. Open items: the board measured
about 1% smaller in the 3–4 November captures than on 2 November (cause not established;
see the last section), and physical depth accuracy is unmeasured. The sections below are
the investigation in order.

Earlier follow-up: [independent verification of the updated calibration](fix-verification-20261103.md)
confirms nine latest regional passes and 16/16 original checks, but only 13/40
hard diagnostic samples. The extreme upper-left limitation remains.

**Conclusion: the board is not the cause.** The edge failures come from the calibration
fit. Each eye's lens model was fitted independently and then frozen during stereo
registration, and the training set barely constrains the extreme image corners. Upper-left
measurements also have elevated per-corner noise. The fit design is fixed in code (joint
stereo bundle adjustment). The data gap needs new static training views; diagnostic holds
must stay out of training.

Source: `pairlab@D03509064`, session `sessions/20261102_231714_262705-reprocessed`,
frozen candidate `3b64dc708343` (fisheye, about 78° half-angle at the horizontal edge).
Guided run `diagnostics/runs/20261103_195218_518706`: 0/40 edge-hold samples pass. All
analyses below used saved observations in memory. No session, candidate, camera or remote
file was modified.

## Board and synchronization ruled out

- **Print scale, aspect and flatness are correct.** Stereo triangulation of central training
  views (field angle <40°, 33 views) gives similarity scale 1.000–1.002, x/y scale equal within
  0.1%, and 0.3–0.5 mm 3D RMS.
- **The camera model, not the paper, shrinks the board at the edges.** The same board
  triangulates 1.4% small in ≥55° training views and 2–5% small in edge holds (upper-left
  initial 0.954, lower-right initial 0.974). A rigid print cannot shrink. A bend large enough
  to shorten chords this much would need about 2 cm of sag, which the per-eye residuals rule
  out.
- **The error is attached to the sensor, not the board.** Rotating the board 90° in place
  leaves the error unchanged. Per-corner residuals do not follow board IDs between
  orientations (r = −0.3 … +0.3). The epipolar check itself uses no board geometry.
- **The eyes are synchronized.** 1,142 consecutive frame pairs give a regression of vertical
  disparity on vertical image velocity equivalent to a −0.2 to −0.3 ms left/right offset
  (r ≈ −0.08). That is negligible at the observed motion.

## Cause A, now fixed: independently fitted lens models

`fit` used to fit each eye with `cv2.fisheye.calibrate`, then call `cv2.registerCameras`
with both lens models fixed. Nothing required both eyes to agree on one board pose. The
frozen model therefore failed its own training data at the image corners. Median signed
angular epipolar error of training corners by quadrant:

| Quadrant | UL | UR | LL | LR |
| --- | ---: | ---: | ---: | ---: |
| Median signed error | +0.10 | −0.10 | −0.32 | +0.38 |

In the lower-right, 90% of corners exceed +0.16.

`stereo_calibration/joint.py` now refines K1, D1, K2, D2, R, T and one shared board pose per
view. It uses every retained, unequal per-eye corner, and lens models stay explicit. It
replaces the registration result only when the training objective improves. Explicitly
supplied external intrinsics are never refined. Replay of the same 76 training views
(holds scaled to the frozen focal length):

| Metric | Frozen | Joint fit |
| --- | ---: | ---: |
| Saved historical checks passing | 9/16 | **15/16** |
| Training views passing the check | 70/76 | 74/76 |
| Triangulated scale, ≥55° training views | 0.9865 | **0.9980** |
| Upper-left hold median, initial / rotated (px) | 1.34 / 1.09 | 0.95 / 0.77 |
| Lower-right hold median, initial / rotated (px) | 1.22 / 1.23 | 0.72 / 0.69 |
| Holds passing | 0/40 | 0/40 |

The joint stage converges in 6 evaluations, about 0.5 s on this data. The complete local fit
took about 28 s, dominated by the existing per-eye fits.

## Cause B: not enough training views at the corners (addressed by far-corner steps)

Capacity check (diagnostic only, never promoted): adding the even-numbered lower-right hold
frames to training lets the same four-coefficient fisheye model pass the held-back odd
lower-right frames 10/10 (median 0.27–0.35 px). All 76 training views still pass. Odd and
even frames come from the same pose, so this shows the model can fit that region, not that
the fit generalizes.

The new `wide_angle_support` fit diagnostic counts training views with at least six
retained corners beyond 55°. For this session:

| Eye | Upper-left | Upper-right | Lower-left | Lower-right |
| --- | ---: | ---: | ---: | ---: |
| Left | 3 | 2 | **0** | 6 |
| Right | 11 | 2 | 2 | 2 |

## Upper-left measurement noise

In upper-left holds, per-eye reprojection RMS stays at 0.39–0.53 px under every model
tested, about twice the training value. Models fitted with upper-left data reach only
about 0.50 px median. The residuals do not follow board IDs; only 3–12% follows corner
parity. Adjacent triangulated corners alternate by about ±4 mm, which is not a physical
surface. The left eye has 26 training outliers against 4 in the right.

The device streams **MJPEG** at 2560×720. Uncompressed **YUYV** is available at 2560×720,
5 fps. Compression combined with peripheral blur is a plausible but **untested**
contributor. Sessions now have an explicit stream format (MJPG by default, YUYV opt-in);
compare the two formats on static corner views before choosing.

## Reporting change

Perspective rectification magnifies native errors up to 5–9.5× at 63–77°. Validation now
also reports `rectified.angular`: ray-angle disagreement times the central rectified focal
length. It is a diagnostic only. Acceptance limits are unchanged, and the native errors
here (about 0.6–0.9 central pixels) are real failures, not just magnification.

## Capture rounds (done)

**Format test (done, 3 November 2026).** MJPEG and YUYV recordings of one hand-held
upper-left pose (same position: centres 3 px apart) gave per-eye reprojection RMS
0.415/0.425 px versus 0.359/0.410 px, unchanged stereo transfer (0.71 px both) and
rectified median 0.68 versus 0.72 px. Compression is not the cause; MJPEG remains the
default. YUYV also delivered about 7 s of blank frames after starting.

**Corner training (done, 3 November 2026).** The guide ends with four far-corner steps:
at least six distinct views each, with at least six corners beyond 55° in that image corner
of both eyes. The session's original 76 training views gave upper-left 3, upper-right 2,
lower-left 0 and lower-right 2; a corner round (then started with a button, since removed)
added 17 views, giving candidate `fd076c3b6531` below. The later evidence-driven workflow
then asked only for three lower-left views (an unstable corner), giving `1ef76af8ff80`.
The 3 November edge holds stayed out of training as held-out regression evidence.

## Final calibration (corner round)

Candidate `fd076c3b6531` (94 training views, joint refinement, corner requirement six)
passed fresh checks in all nine regions. Earlier saved checks: 9/16 → 16/16. Held-out
3 November edge holds, rectified median: lower-right 1.22 → 0.41–0.49 px (13/20 frames
pass), upper-left 1.09–1.34 → 0.63–0.68 px (still failing). Upper-left passed only on its
fourth attempt (0.498 px).

## Pass/fail check and the upper-left

**The perspective check exaggerated edge errors.** The check measured vertical epipolar
error in a perspective rectification. For this ~160° lens that magnifies errors toward the
edges, most along the top row because the left optical centre is about 36 px below the
image centre. Ratio of perspective to equal-angle error for the fresh checks:

| Region | Centre | Bottom | Left | Right | Top | Upper-left | Upper-right | Lower-right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perspective / equal-angle | 1.02 | 1.08 | 1.04 | 1.03 | 1.37 | 1.25–1.42 | 1.30–1.67 | 1.09–1.55 |

Policy `regional_retries_v4_equal_angle` keeps the limits (median < 0.5 px, P95 < 2 px)
but measures elevation angles about the baseline at the central rectified pixel scale,
the equal-angle (LATLON) rectification [recommended by mrcal](https://mrcal.secretsauce.net/stereo.html)
for wide fields of view. Each candidate keeps the policy it was created under; older
candidates are never re-scored. Under v4, all 16 fresh check attempts of this session,
including the 7 earlier failures, would pass.

**Upper-left still has a real, consistent error.** Equal-angle errors there are a bias,
not scatter: mean +0.44 px over all four attempts (spread 0.21), and +0.41/+0.42 in the
held-out holds before and after a 90° board rotation. Per-eye residuals in that corner
average under 0.05 px, so each lens fits; the two eyes disagree slightly there.
Lower-right shows a similar bias (+0.33 to +0.45); upper-right and lower-left are small.

**More views reduce it.** Diagnostic refits of the same session (never promoted):

| Upper-left training views | Bias at fresh upper-left checks | Bias at held-out upper-left holds |
|---:|---:|---:|
| 0 | +0.55 | +0.55 |
| 3 (two random draws) | +0.49 / +0.50 | +0.48 / +0.50 |
| 6 (current) | +0.44 | +0.43 |
| 6 + 3 upper-left check poses | +0.32 (held-back attempt) | +0.36 |

The bias has not levelled off at six views. Under v4 the upper-left would pass with only
about 0.06 px margin at six views.

## Evidence-driven, bounded workflow

A fixed corner count asks for views that may not help. Leaving each corner view out of the
final session in turn (25 refits) gives the largest 95th-percentile change of each
corner's equal-angle stereo alignment:

| Corner | Views | Largest single-view effect |
|---|---:|---:|
| Upper-left | 6 | 0.10 px |
| Upper-right | 7 | 0.20 px |
| Lower-left | 6 | **0.76 px** |
| Lower-right | 6 | 0.31 px |

Lower-left depends on a single view; upper-left is stable but biased. The workflow now:

- keeps a minimum of six views per far corner;
- adds per-corner alignment stability to the leave-one-view-out readiness test (same
  0.5 px budget); an unstable corner automatically gets three new views;
- recaptures a failed check once, then after a second calibration failure adds three new
  training views in that area and refits (corner targets rise so old views cannot satisfy
  the round); placement and detection failures never trigger training;
- caps automatic rounds (two per area, three for stability) and then stops with a report;
- removes the manual retry and extra-views buttons.

## Millimetres, corner reliability and the blur gate

Pixel checks measure whether the two cameras agree (what rectified stereo matching
needs); they do not measure depth error, and the vertical check cannot see horizontal
(disparity) errors at all. For calibration `1ef76af8ff80`, the nine fresh checks
(boards at 250–415 mm) reconstruct the board as follows:

| Region | Median length error | RMS | Size | Corners far off the board shape |
|---|---:|---:|---:|---|
| Centre / top / bottom | 0.28–0.50 mm | 0.40–0.63 mm | −0.3 to −0.5% | none |
| Left / right / lower corners | 0.62–1.15 mm | 1.1–1.8 mm | −0.6 to −1.4% | a few, 2.5–6.5 mm |
| Upper-left | 1.47 mm | 4.54 mm | −1.0% | IDs 6, 13 (about 18.5 mm) |
| Upper-right | 3.71 mm | 7.51 mm | −0.7% | 8 corners, 11–36 mm |

The flagged corners are mislocated in the image, not mis-modelled: in upper-right the
left camera puts IDs 16 and 7 about 2 px off horizontally while the right camera is
clean. Refining the same corner with 2–7 px windows moves it by up to about 2 px, so
the image does not define it. Across the session's 143 images this window dependence
is 0.27 px median near the centre, 0.53 px at 55–65° (90th percentile 3.6 px) and about
2 px beyond 65°: small, blurred squares at the fisheye periphery.

Excluding training corners above 0.7–1.5 px of window dependence changed held-out
results by no more than noise (holds 39/40 throughout, median length error
0.87 → 0.79–0.88 mm), because the existing training outlier filter already removes
the worst ones; it was not adopted. Instead:

- every frame records each corner's window dependence (`corner_spread_px`);
- capture is refused, with an instruction to hold still or move closer, when the
  median corner in either eye exceeds 1.0 px (1 of the session's 286 eye-images did);
  the hold keeps its most precise frame;
- the millimetre report adds the median length error, overall size error and the
  corners far off the board shape (robust refit; at least 2 mm and three times the
  view's median), and each check lists its capture sharpness.

The boards consistently reconstruct 0.3–1.4% small at these distances. Physical depth
accuracy at the working distance still needs an independent reference.

## Board-size drift between captures

The 0.3–1.4% size deficit is not a method bias: it depends on when images were taken.
Reconstructed with calibration `1ef76af8ff80`, the board measured +0.3% (training) and
+0.1% (checks) on 2 November, but −1.0%/−0.5% on 3 November and −1.4%/−0.7% on
4 November. The change is constant rather than proportional to depth (fit RMS 0.52
versus 0.65), and the one-camera distance from the printed size versus the stereo
distance moved from −0.2% to +0.6%. That matches a changed board or a ~0.5 mm change
in camera spacing, not a sideways rotation or a focus change. The operator believes
the same board was used; the cause is not established.

Verification now reports `size_consistency`: the median difference between the current
checks and the training views' size trend at the same distance, with a warning above
0.5% once five checks exist. On this session it warns at −0.96% (±0.24%) for the final
checks, and stays quiet for 2 November training versus 2 November checks (−0.23%
±0.11%). It is a warning only. For millimetre use: one rigid board, measured square
size entered in setup, training and checks in one sitting, and a known distance checked
at the working range.
