#!/bin/bash
# gimm-vfi-r kernels 1080p: A/B of the sr_conv convblock (SR_DECODER) vs cudnn_hacc, one band and the full frame.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q127; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_sr
$L .venv/bin/python $W/ab.py gimm-vfi-r:1080x1920 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
rm -rf $TMPDIR
