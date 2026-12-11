# Adaptive guided calibration

The dashboard owns the collect → fit → assess → verify loop. The operator follows
the next movement and holds the board steady; no manual extra-training step is
required. Completion means the defined evidence checks passed. It does not mean a
proof of global optimality, verified physical accuracy, or verified unseen pixels.

## Decisions and guidance

0. Stereo sessions start with the board resting on the work surface, wherever it is in
   the view: the first placement anywhere, each later one at least half the board's own
   apparent length from every earlier one (grey rings on the preview). There are no fixed
   spots: a fixed spot can fall off the surface (on the 5 November local rig a "bottom"
   spot lay beyond the table edge, behind the camera rod). From three placements the
   operator may end the step with "No room for more on this surface", recorded and
   reported. Extra placements after a failed surface check only need a new pose. A
   placement is saved only when the board rests (rigid motion <0.8 px over 1 s) and is
   recorded as a surface view because the guide asked for it. The placements' corners
   define the surface plane; a placement off it (beyond 3% of the distance, at least
   15 mm) is excluded from the plane and reported. Propped views were dropped: they
   never improved a measurement and were hard to place at table height. New candidates add two fresh surface checks between those
   placements; a check off the plane is a placement failure (recapture only). A failed
   surface check that needs training asks for two more resting views.
1. Establish nine image regions, a nearer distance and both signs of tilt about
   both board axes. One capture can satisfy more than one movement. A small
   provisional fit improves pose guidance; it cannot qualify the result.
2. Fit the two intrinsics and stereo extrinsics using training observations only.
   Assess sensitivity by refitting after omitting each training view in turn.
3. If sensitivity is excessive, prioritize the influential views' orientation
   and image region. The explanation identifies left intrinsics, right intrinsics
   or stereo alignment. Duplicate suppression asks for a varied supporting pose.
   New observations, not previous coverage, must satisfy the requested goals.
4. Once fit residuals and sensitivity pass, freeze the candidate and collect nine
   fresh regional checks. Each first failure stays on screen with its image,
   region, attempt, measured values and limits. Recapture the same region after
   a new stable hold; a different pose is optional for a retry.
5. A failed check gets one automatic recapture. A second calibration (geometry or
   alignment) failure in the same region under the same candidate requests new
   training there: three more far-corner views for a corner region, otherwise the
   position plus the least-supported tilt. Earlier views cannot satisfy the round.
   Refit, reassess stability, and verify all nine regions again. Placement and
   detection failures only request a recapture. Automatic rounds are recorded with
   their trigger and capped (two per region, three for stability); at the cap the
   workflow stops with a report instead of retrying, and reopening reproduces that
   decision. There are no manual retry or extra-view buttons. Numerical solver
   failures request additional tilt/distance support. Camera, disk or worker faults
   remain visible operational errors rather than success.
6. The latest fresh attempt per region qualifies the current candidate. Every
   earlier image and metric remains visible as replaced or historical evidence.
   Old checks never become training observations or qualify a new fit.

The guide's circle is a position tolerance for the **centre of the printed
pattern**, displayed as a white cross on the exact measured frame. Its radius is
10% of the shorter sensor dimension (72 px for 1280×720 per eye). Both preview
paths and capture gating use this same true pixel circle. The board need not fit
inside it, and edge positions allow tilting. Dedicated tilt goals intentionally
show the animated printed edge instead of a position circle. Faster live video
never receives stale corner/cross overlays; its instruction refers to the pattern
centre directly.

## Stability measurement and stopping rule

For every leave-one-view-out refit, measure:

- Left/right intrinsic changes: reproject fixed baseline camera rays through the
  alternative intrinsic model and compare native sensor pixels.
- Stereo change: hold baseline left-camera board points and right intrinsics fixed,
  apply the alternative camera-to-camera transform, and compare right sensor pixels.

Each component uses the P95 displacement across all observed rays/working distances.
The largest component over **every** omitted view must be ≤0.5 px. Failed or
non-finite refits fail this gate. The 0.5 px target is an engineering budget (half
our 1 px reprojection target), not a universal threshold established by a paper.
This deterministic influence test does not estimate a statistical confidence bound.
Full nonlinear refits include the existing training-only corner filtering; validation
corners are never filtered. The work runs in the existing process worker while
camera acquisition and preview remain live. Cost grows with training set size.

Final acceptance additionally requires training RMS <1 px and all nine latest fresh
checks to pass per-eye and bidirectional stereo reprojection RMS <1 px, canonical
full-field rectified vertical median <0.5 px and P95 <2 px, and valid geometry/position.
Canonical rectification is reconstructed from K/D/R/T; changing preview P matrices
or cropping does not change acceptance. All-corner and visible-viewport rectified
statistics are displayed separately. Triangulated board-length and plane residuals
are diagnostic, since the calibration board itself defines scale.

Reports expose separate `geometry_status` and `rectification_status` values:
`pending`, `passed`, or `failed`. Geometry includes training residuals, stability,
native-camera geometry and valid regional placement. Rectification describes the
canonical full-field vertical check. Each requires current evidence in all nine
regions to pass; replaced and historical checks cannot qualify either result.
Missing measurements remain pending or failed, never inferred passes. The existing
overall acceptance policy is unchanged, and historical candidate files are not
rewritten to add these presentation fields.

The rectified thresholds are application budgets, not universal calibration or
physical-depth guarantees. Fisheye-to-perspective projection can magnify small
sensor-coordinate errors at the edges. Native-camera, full-field rectified and
visible-output errors are shown together with corner counts; the latter subset
does not replace full-field acceptance. See the [independent investigation and
fix report](bug-report-local-edge-review-20261103.md).

Repeated adaptive checks are **not an untouched statistical test set**. Systematic
bias (warped board, wrong dimensions, lens-model mismatch, moving rig) can persist
through repeated collection. The system stays incomplete while its criteria fail;
it cannot repair those physical causes or promise finite convergence. Independent
reference measurements remain necessary for a physical accuracy claim.

## Approximate progress

The percentage weights training movement coverage 45%, sensitivity score 25%, and
current-candidate fresh regional passes 30%. Sensitivity score is
`min(1, 0.5 / worst_shift_px)`, or zero if unavailable/failed. Only successful
completion shows 100%. These weights express workflow progress, not a probability,
accuracy percentage or wall-clock ETA. The value may fall after a refit.

The minimum remaining capture count combines a lower bound for pending training
movements with remaining fresh checks. Position and tilt can share a capture;
opposite tilts require separate poses. Unknown future retries are not predicted.
The display says “at least” and reassesses after every fit/check.

Capture hold is a separate, prominent bar with an explicit zero. Capture eligibility
alone means waiting for a steady board, not that an image is being saved. Movement
or timing gaps can reset this short hold. Calculation progress retains its worker
stages and completed stability checks, separately from evidence readiness.

## Research basis

[mrcal, *How to calibrate*](https://mrcal.secretsauce.net/how-to-calibrate.html) and
its [choreography study](https://mrcal.secretsauce.net/tour-choreography.html) find that
tilted close-ups constrain intrinsics best and that far, head-on views cannot separate
focal length from range; stereo extrinsics need joint views. We keep the close-up steps
(removing close views made the table-top error worse, 1.2% to 1.7%) and add resting
views at the working distance, where the disparity is small and the relative rotation
matters most. Held-out on 11 table placements of the
4 November rig, the board's size error on the table fell from 1.11% to 0.55% on average.
About +0.55% remained: 3, 5 or 8 resting views gave 0.67%, 0.61% and 0.59%, and
dropping close views (<17 or <20 cm) gave 0.67% and 0.58% while worsening the close
checks. The surface size warning is therefore at 1%. These are rig measurements, not a
general accuracy guarantee.

[Hagemann et al., *Inferring bias and uncertainty in camera calibration* (2021)](https://arxiv.org/abs/2107.13484)
distinguish model bias from parameter uncertainty and propose resampling and
model-independent mapping metrics. This motivates checking parameter sensitivity
beyond training RMS. Our deterministic leave-one-view-out diagnostic is a simpler
engineering method, not their full uncertainty/bias estimator.

[Rojtberg and Kuijper, *Efficient Pose Selection for Interactive Camera Calibration*](https://arxiv.org/abs/1907.04096)
use uncertainty to select informative poses and guide users toward a quality target.
This motivates feedback that requests specific orientations and image areas. Our
influential-pose reinforcement is a heuristic, not their uncertainty optimization.

[Peng and Sturm, *Calibration Wizard* (ICCV 2019)](https://pengsongyou.github.io/files/iccv19-wizard.pdf)
optimize proposed poses using geometric and corner uncertainty. Their paper discusses
a possible stopping criterion based on uncertainty reduction but does not implement
one. We therefore do not claim a proven universal stopping rule from that work or
that a method tested with monocular calibration establishes stereo fisheye accuracy.

## Supplied-session regression

Session `20261102_213601_206108` contains 13 training and nine check captures.
Excluding unintended black-box training image `e7a3dc263ef5` leaves 12 cardboard
views. Their refit has left/right/stereo RMS approximately 0.299/0.187/0.296 px
and baseline 59.170 mm. Those small residuals alone are insufficient: omitting
bottom-tilt view `4eca66f66bd7` shifts right-camera predictions by approximately
5.51 px P95. The adaptive policy requests bottom-tilt support and the relevant
image regions instead of declaring completion. The numeric-only regression fixture
preserves this case.

The original lower-left check had canonical rectified P95 about 3.02 px, while
its visible-viewport P95 was about 0.83 px. Keeping both scopes visible explains
why a preview can look acceptable while the full-field check fails. Original
training/detection results reproduce on this machine; this does not indicate a
cross-machine numerical regression. Physical ground truth was not supplied.

## Upgrade and verification

Runtime sessions are explicitly version 3. `upgrade-session` locks the source,
copies a complete sibling backup, stages conversion/refit, then atomically commits
the new manifest. Images and old candidate files are preserved. Explicit training
exclusions are recorded with reasons. An interrupted commit can be retried against
the intact backup. The upgraded candidate requires the same adaptive checks and
fresh verification; historical images do not become fresh evidence.

Tests cover synthetic fisheye/pinhole/rational geometry, partial and unequal corner
sets, influential recorded views, failed resampling, automatic repeated refinement,
rectification-only failures, replacement history, pixel-exact guide tolerances,
new-frame holds, upgrade locking/interruption and frontend feedback. Live capture
on the other machine and completion with newly collected physical views still
require a hardware session.

On this workstation, three complete refit-plus-stability runs on the 12 retained
views took a median 0.90 s and maximum 0.98 s (see
[benchmark measurements](adaptive-benchmark-20261102.json)). This excludes detection
and disk persistence and is hardware/load dependent. The full Python suite passed
101 tests and two subtests; the subsequent nine-test readiness run also covers the
added worker-completion/resume case. All nine frontend checks, Ruff, wheel build,
and Chrome replay/targeted-guidance smoke checks passed. Browser inspection used
saved replay frames and an intercepted guidance-state fixture, not a live camera.

The supplied session was upgraded in place, with a verified complete backup at
`/home/pairlab/Downloads/20261102_213601_206108.backup-before-v3`. All 29 original
non-manifest files are byte-for-byte unchanged. New candidate `d6912dbcbe40` has
readiness 38% and requests bottom-edge tilt first. Its historical lower-left
full-field rectified P95 remains 2.97 px; no historical check qualifies the new fit.
Resume with `stereo-calibrate gui --session /home/pairlab/Downloads/20261102_213601_206108`.
The initial remaining-capture lower bound is 14 and can change as new evidence arrives.
