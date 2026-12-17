#!/bin/bash
# gimm-vfi-r 1080p profile after O43 (module + op times).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q136; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
$L .venv/bin/python results/kgap_trt/gimm_sr/prof_mod.py gimm-vfi-r < /dev/null 2>&1 | grep -v USDT > results/kgap_trt/gimm_enc/prof_o43.log
rm -rf $TMPDIR
