# Stereo compatibility entry points

The old script paths now delegate to shared modules in `stereo_calibration`.
Use the [main README](../README.md) for the supported workflow and options:

```bash
uv run stereo-calibrate gui
uv run stereo-calibrate intrinsics --images charuco_left --model fisheye --output output/left
uv run stereo-calibrate stereo --left-images charuco_left --right-images charuco_right \
  --model fisheye --output output/stereo
uv run python -m stereo_calibration.viewer --params output/stereo/stereo_params.npz
```

`capture_stereo.py` and `crop_stereo.py` delegate to the manual capture and splitting
modules; new outputs are lossless PNGs. The default board is the verified A4 7×5
38/30 mm target. Specify `--board existing-20mm` for historical 11×8 images.
The legacy calibration scripts accept the shared CLI's options (`--help`), including
an explicit model and output folder; they no longer guess the latest parameter file
or run separate solvers. `execplan/` contains historical designs.
