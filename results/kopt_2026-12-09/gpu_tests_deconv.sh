#!/bin/bash
# cudnn_hacc.module_deconv (rife, ema_vfi, midas_beit) + gfpgan on module_conv_fused_bias: test + kernels goldens
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
/home/florian/projects/shared/bin/gpulock timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_cudnn_hacc.py tests/test_golden.py::test_gpu -k "not test_gpu or (kernels and (rife or ema or gfpgan or midas or zoedepth))"
