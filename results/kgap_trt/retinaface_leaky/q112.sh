#!/bin/bash
# retinaface kernel profiles at 1080p (kernels mode)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q112; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/retinaface_leaky
$L .venv/bin/python results/kgap_trt/gap_scan2/prof.py retinaface-resnet50 retinaface-mobilenet0.25 < /dev/null 2>&1 | grep -v USDT > $W/prof.log
rm -rf $TMPDIR
