#!/bin/bash
# Re-measure of the 4 rows not exported on 2026-12-07 (input differed from the floor row); like run.sh, own worktree.
#   OUT=results/kgap_trt/official/<block>.jsonl run_t1.sh REF ...
set -eu
W=/home/florian/projects/experiments/017-fastforks-lib/wt-t1fix
cd $W
T=$HOME/.cache/ff_r5_tmp/tmp_t1fix
mkdir -p "$T"
export TMPDIR=$T FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$W/src:$W/results/kgap2/graphenv
set +e
/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python tools/speed_check.py run --out "$OUT" --sides lib --force --modes kernels \
  --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 175" --timeout 200 --only "$@" < /dev/null
rm -rf "$T"
