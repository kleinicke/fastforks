#!/bin/bash
# fused conv bias only for channel counts that are multiples of 8; geocalib on module_conv_fused_bias: tests, goldens, speed
set -x
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_cudnn_hacc.py
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and (geocalib or anysplat or mvsplat or megaflow or depthsplat or recover or resplat or vggt or lingbot or gfpgan)"
.venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "$G timeout 600" --only geocalib-pinhole anysplat mvsplat-re10k megaflow vggt-1b lingbot-map --out results/kopt_2026-12-09/geocalib/speed_align.jsonl
