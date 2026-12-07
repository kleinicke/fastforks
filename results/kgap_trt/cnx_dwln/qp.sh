#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxqp; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python results/kgap_trt/cnx_dwln/probe.py wd-convnext-tagger-v3 convnext_tiny.fb_in22k_ft_in1k convnextv2_base.fcmae_ft_in22k_in1k < /dev/null 2>&1 | grep -v -i warn
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxqp
