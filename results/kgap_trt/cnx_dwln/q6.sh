#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq6; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
W=results/kgap_trt/cnx_dwln
for E in dw_conv; do
  EXTRA=$E PYTHONPATH=$G:$PWD/src /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/prof2.py convnext_tiny.fb_in22k_ft_in1k 224 224 < /dev/null 2>&1 | grep -v -i warn | head -25 >> $W/prof2.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq6
