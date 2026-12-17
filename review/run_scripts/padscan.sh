#!/bin/bash
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_padscan FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
mkdir -p $TMPDIR
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src:$PWD
.venv/bin/python tools/speed_check.py run --out results/kgap_trt/final/trace_pad_2026-12-04.jsonl --sides lib --modes kernels --trace-diff \
  --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 450" --timeout 500 --no-core
