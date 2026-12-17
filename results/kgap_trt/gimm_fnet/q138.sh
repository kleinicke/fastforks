#!/bin/bash
# gimm-vfi kernels: reflect-padded convs on cudnn_hacc A/B (ab_refl.py).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q138; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_fnet
$L .venv/bin/python $W/ab_refl.py gimm-vfi-r:1080x1920 gimm-vfi-r:544x960 < /dev/null 2>&1 | grep -v USDT >> $W/ab_refl.log
rm -rf $TMPDIR
