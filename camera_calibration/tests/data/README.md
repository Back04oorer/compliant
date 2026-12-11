Current detection uses native OpenCV ChArUco localization, without an application
corner postpass. See [the transition report](../../docs/native-opencv-transition-20261103.md)
for parity checks and explicit small-board accuracy limitations. The two seed-only
fixtures below are retained as historical investigation evidence; tests of the
removed custom refinement helpers are no longer part of the suite.

`charuco_stalled_corner.png` is a 61 × 61 grayscale crop of the right camera's
decoded pixels from diagnostic retake frame 483, ChArUco corner 35 (11 October
2026 local time). It contains only the printed pattern. The crop origin in the
right image is (1350, 663).

The selected CLAHE estimate was (33.151855, 33.455688) in this crop. A native
3-pixel-half-size `cornerSubPix` call returns that estimate unchanged: the true
correction exceeds its window. Native-image detection and refinement from nearby
seeds locate the corner at approximately (30.5546, 30.3564). This fixture catches
the silent failed refinement without needing camera hardware or a fitted model.

`charuco_skewed_corner.png` is a 135 × 144 grayscale crop of the left camera's
decoded pixels from diagnostic retake frame 262, ChArUco corner 68 (11 October
2026 local time). It contains only the printed pattern. The accompanying JSON
records the crop origin (1299, 677), native-image corner estimates and their IDs.
The board has 11 × 8 squares, 20 mm squares, 15 mm markers, DICT_5X5_100 and the
legacy layout.

Historically, the tilted target seed stayed near (78.6482, 99.6437) with a native 3-pixel
search. A larger native window with nearby seeds locates the printed junction
near (79.5, 103). This exercises recovery of a contrast-derived seed in the
original image, without a fitted camera model or stereo error. Production now
delegates localization to CharucoDetector and does not apply this recovery path.

`charuco_native_edge.png` contains original unscaled pixels from the left eye of
capture `0dc10ab771c2` in session `20261102_231714_262705`, cropped at (140, 50)
to 160 × 190 pixels. Its JSON records the source hash, board identity and coarse
visible regions of junctions 1 and 6. These bounds are not subpixel ground truth.
The former tight postpass moved both measurements outside these regions. The
fixture also exercises a partial board with eight detected corners.

`charuco_skewed_known_geometry.png` is an ideal planar target rendered through a
known virtual fisheye model. The JSON defines the board, camera, pose, true corner
coordinates and crop origin. OpenCV's board texture is sampled by ray-plane
intersection at fourfold supersampling, blurred at sigma=1 native pixel and
area-downsampled with pixel-centre offsets accounted for. The old postpass has
0.582px RMS and 2.254px maximum error, although the camera and board are exact.
An eightfold rendering independently reproduced the failure (2.269px maximum).
The regression requires all 24 corners, RMS <0.2px and maximum <0.4px. It tests
detector accuracy against geometry, not against a fitted stereo residual.

`charuco_marker_recovery.png` is a 476 × 448 grayscale crop from the left eye of
retake frame 344, at origin (1020, 453). It shows the printed board and a small
surrounding area. Native detection finds 38 markers and 52 corners. OpenCV's
board-based rejected-marker recovery finds 43 markers and 68 corners, preserving
all 52 original corner IDs. It exercises marker recovery in the tilted, blurred
left view without fitted camera parameters, temporal history, or hardware.

`cardboard_training.json` contains only native corner observations and board
configuration from the 12 cardboard training images in session
`20261102_213601_206108` (2 November 2026). The unintended black-box target
`e7a3dc263ef5` is explicitly excluded. No images or machine metadata are included.
It checks that low residuals do not hide high dependence on bottom-tilt capture
`4eca66f66bd7`, and that adaptive guidance selects supporting poses.

`recorded_edge_verification.json` contains native numeric observations and frozen
models from session `20261102_231714_262705` on D03509064. Its 74 training records
support exact replay of candidates `fbdc5c46e1ce` (35 views) and `a2a86654ad53`
(38 views), including original training-only removed corner IDs. Six validation
records reproduce centre passes and repeated upper-left/lower-right failures under
the original 72/74-view candidates `55abcdf3abe2` and `a92556e6336c`. It has no images,
machine credentials or live-camera dependency. Lifecycle tests import these frozen
models; they do not claim to derive a model from the check observations. Placeholder
test frames are used only for temporary persistence/retry tests.
