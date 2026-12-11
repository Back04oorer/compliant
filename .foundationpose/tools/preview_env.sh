# Sourced by the RGB-D preview and its GPU diagnostics.
fp_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$fp_dir/preview-env/bin:$fp_dir/preview-cuda/bin:$PATH"
export CUDA_HOME="$fp_dir/preview-cuda" PYOPENGL_PLATFORM=egl
export PYTHONPATH="$fp_dir/source:$fp_dir/pytorch3d${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$fp_dir/preview-cache/extensions" MAX_JOBS=2
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fp_base=$("$fp_dir/preview-env/bin/python" -c 'import sys;print(sys.base_prefix)')
for inc in "$fp_base"/lib/python3.11/site-packages/nvidia/*/include; do
    [[ ! -d "$inc" ]] || export CPATH="$inc${CPATH:+:$CPATH}"
done
