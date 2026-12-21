#!/bin/bash
# gimm-vfi kernels: A/B of channels-last / cudnn_hacc RAFT encoders and latent encoders.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q133; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_enc
$L .venv/bin/python $W/ab.py gimm-vfi-r:1080x1920 gimm-vfi-r:540x960 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
rm -rf $TMPDIR
