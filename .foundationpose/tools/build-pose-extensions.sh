#!/bin/sh
set -eu
fp_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$fp_dir"
./run python -m pip install --no-deps --no-build-isolation ./nvdiffrast
env PYTORCH3D_FORCE_NO_CUDA=1 ./run python -m pip install --no-deps --no-build-isolation ./pytorch3d
