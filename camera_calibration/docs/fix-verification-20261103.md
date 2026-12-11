# Verification of the updated calibration, 3 November 2026

**The calibration has substantially improved and legitimately passes the current
nine-region workflow. The original extreme-edge problem is not completely fixed.**
All 16 original historical checks now pass, but only 13/40 frames from the harder
held-out diagnostic holds pass. All 20 upper-left hold frames still fail the
unchanged median requirement. No further capture is needed to establish that
remaining limitation.

## Exact candidate reviewed

- Remote: `pairlab@D03509064`, `sessions/20261102_231714_262705-reprocessed`.
- Code: `3ea48c8`, including joint refinement and far-corner training guidance.
- Candidate: `fd076c3b6531`, created **2026-11-03 11:47:00 UTC**.
- Training: **94 views**, up from 76; the added 18 were captured separately from
  the earlier diagnostic holds. The frozen diagnostic frames were not training
  observations for this candidate.
- Corner support reported by the current guide: **6 / 7 / 6 / 6** views, for upper
  left / upper right / lower left / lower right, against the six-view requirement.
- Joint refinement converged in six evaluations. Combined training point RMS:
  **0.4121 → 0.2741 px**. Final left/right joint residual RMS: **0.2746 / 0.2736 px**.
- Saved leave-one-view-out stability: **0.42694 px**, below the unchanged 0.5 px
  bound. This stability computation was inspected, not repeated during this audit.

The session manifest hash before and after this read-only review was
`69575f2135634dc5409bbfb569b84072a2cd056696843f9ea1964901497d1714`.
No fitting, camera restart, threshold change, or session/candidate write occurred.

## Fresh regional verification is real, but includes retries

Independent evaluation of the saved observations reproduces all nine latest
regional passes. Each qualifying capture is newer than this candidate and absent
from its training IDs. The current policy is still `regional_retries_v3`: latest
fresh attempt per region, with all replaced failed attempts retained.

| Region | Latest median (px) | Latest P95 (px) | Successful attempt |
| --- | ---: | ---: | ---: |
| Centre | 0.1564 | 0.4227 | 1 |
| Upper left | **0.49795** | 0.9397 | **4** |
| Top | 0.2684 | 0.8014 | 1 |
| Upper right | 0.2721 | 1.2670 | **3** |
| Right | 0.2148 | 0.4550 | 1 |
| Lower right | 0.3181 | 0.8534 | **3** |
| Bottom | 0.1220 | 0.3030 | 1 |
| Lower left | 0.1379 | 0.6602 | 1 |
| Left | 0.2918 | 0.8133 | 1 |

Acceptance remains full-field median **<0.50 px**, P95 **<2.00 px**, with all
native geometry RMS requirements **<1.00 px**. The new angular diagnostic does
not replace these gates. All nine latest captures satisfy the complete checks.

There were **16 attempts under this final candidate: nine passed and seven
failed**, across different poses and regions. This is not a statistical success
rate for an identical pose. The first three upper-left medians were 0.5170,
0.5045 and 0.7005 px; the accepted value has only **0.00205 px** margin. The two
earlier lower-right attempts failed at median/P95 0.6247/2.1192 and
0.5151/3.1922 px. The accepted lower-right pose also moved inward: normalized
centre x changed from approximately 0.84 to 0.77, with increased apparent board
size. Passing the regional circle is not proof that every pose within it passes.

Re-detecting all **16 original PNGs** reproduced both eyes' IDs and coordinates
exactly. Direct `cv2.fisheye.undistortPoints` with the saved matrices reproduced
the application median/P95 values within 1e-9 px. Thus the reported passes and
failures are not a stale display or a point-persistence discrepancy.

## Replay of the original failures

These comparisons use identical recorded points, without removing failed
validation corners. The old 16 saved checks improve **9/16 → 16/16**. The harder
40 spaced diagnostic samples improve **0/40 → 13/40**:

| Held-out pose | Previous median (px) | Current median (px) | Current P95 (px) | Current complete passes |
| --- | ---: | ---: | ---: | ---: |
| Upper left, initial | 1.3405 | **0.6848** | 1.7669 | **0/10** |
| Upper left, rotated | 1.0921 | **0.6386** | 1.9421 | **0/10** |
| Lower right, initial | 1.2183 | **0.4932** | 1.5094 | **5/10** |
| Lower right, rotated | 1.2287 | **0.4121** | 1.1758 | **8/10** |

Median/P95 entries are medians across each hold's ten frame statistics. Complete
pass counts apply the thresholds to each individual frame, not to these summaries.
All 40 now pass native geometry checks. The remaining 27 failures exceed the
rectified median limit; seven upper-left frames also exceed the P95 limit.

The current canonical focal scale is 474.808 px versus the previous 469.289 px.
Holding scale fixed to the previous value changes the new pass count to 14/40,
but both upper-left holds remain 0/10. The conclusion does not depend on this
small projection-scale change. Old recordings are regression evidence, not fresh
verification credit, and comparison assumes unchanged camera mounting/focus.
The seven fresh failures also demonstrate limited margin independently of that
historical-data assumption.

## What improved and what remains

The 76-view joint-fit experiment alone passed 15/16 old checks but 0/40 hard
samples. The new 93-view candidate passed 16/16 and 11/40; adding one more
upper-right training view produced the current 94-view candidate and 13/40.
Together these results support the joint fit and added corner coverage as useful
corrections. This audit does not independently measure physical board flatness,
hardware synchronization, or metric depth accuracy.

The current candidate is qualified under the existing regional retry policy.
It should not yet be described as reliably meeting the 0.5 px alignment target
at the original extreme upper-left footprint. The existing saved upper-left
images are sufficient for further investigation; changing thresholds or asking
for more repetitions would not establish a repair.

## Reproduction artifacts

`output/fix-verification-20261103/` contains the frozen session/API snapshots,
`analyze.py`, `analysis.json`, `analysis.log`, the 16 original current-candidate
validation images, `check_images.py`, `image-checks.json`, `image-checks.log`,
and `edge-before-after.png`. The current report was recomputed locally with the
locked environment. Generated data and images remain outside Git.
