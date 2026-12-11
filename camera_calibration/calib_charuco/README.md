# Single-camera compatibility entry points

These scripts delegate to the maintained `stereo_calibration` package. From the
repository root, use:

```bash
uv run stereo-calibrate intrinsics --images /path/to/images --model pinhole --output output/mono
uv run python -m stereo_calibration.viewer --mono --params output/mono/intrinsics_pinhole.npz
```

The default board is A4 7×5, 38/30 mm, `DICT_APRILTAG_25h9`, modern layout. Select
`--board existing-20mm` for historical 11×8 data, or provide `--board-json`.
Lens models are explicit; the old manual marker-coordinate solver is removed.
See the [main README](../README.md). Files in `execplan/` are historical designs,
not current command documentation.
