#!/bin/bash
# swin_mlp wide widths + HAT OCAB + fused-bias switch: parity tests, swin goldens re-recorded (new lib id), fused-bias goldens checked
set -x
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G=/home/florian/projects/shared/bin/gpulock
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_swin_mlp.py tests/test_cudnn_hacc.py
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and (swinir or hat or drct or swin2sr)" --record
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and (anysplat or mvsplat or megaflow or geocalib)"
