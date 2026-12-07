#!/bin/bash
# Official kernels floor rows (docs/data/speed.jsonl procedure, results/kgap_trt/graphenv_kernels.sh host env:
# native allocator, OMP 4, 1 torch thread) for the refs given as arguments; one gpulock-low (timeout 175) per job.
#   OUT=results/kgap_trt/official/<block>.jsonl run.sh REF ...
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_offic
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p "$T"
export TMPDIR=$T FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$PWD/results/kgap2/graphenv
set +e
.venv/bin/python tools/speed_check.py run --out "$OUT" --sides lib --force --modes kernels \
  --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 175" --timeout 200 --only "$@" < /dev/null
echo "rm $T"; rm -rf "$T"
