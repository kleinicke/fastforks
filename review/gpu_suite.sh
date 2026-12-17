#!/bin/bash
# Usage: review/gpu_suite.sh <worktree> <unit> [gpu_suite.py args]   e.g. ... wt-x gpusuite --log runs/x/gpu_suite.log --skip-done old.log
# One capped systemd unit (RAM cap 26G, tiny swap), tests run from <worktree>, the runner holds gpulock per group.
set -e
E=/home/florian/projects/experiments/017-fastforks-lib; C=/home/florian/.cache/ff_r5_tmp
W=$(readlink -f "$1"); U=$2; shift 2
WP=$(cat $C/wp):/home/florian/projects/data/gated_models
mkdir -p ~/.cache/ff_gpu_suite
exec systemd-run --user --unit="$U" -p MemoryMax=${FF_SUITE_RAM:-26G} -p MemorySwapMax=2G --working-directory="$W" \
  -E FF_GPU_LOCK=/home/florian/projects/shared/bin/gpulock -E FF_SUITE_TMP=$HOME/.cache/ff_gpu_suite -E TMPDIR=$HOME/.cache/ff_gpu_suite \
  -E FASTFORKS_KERNEL_PATH=$E/fastforks/build/kernels:$C/kb/cached_kernels -E FASTFORKS_WEIGHTS_PATH=$WP \
  -E FASTFORKS_GOLDEN_PATH=$E/golden -E FASTFORKS_CACHE=$C/cache -E HOME=$HOME -E PATH=$PATH -E FASTFORKS_NONCOMMERCIAL=1 -E FF_TEST_DEFAULT_CACHES=1 \
  python3 $(dirname "$(readlink -f "$0")")/../tools/gpu_suite.py --worktree "$W" "$@"
