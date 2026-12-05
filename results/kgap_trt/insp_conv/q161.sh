#!/bin/bash
# O49: graph peak of nhwc.py variants 3 and 15 (conv3 on cuDNN).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q161; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
echo "## q161 $(git rev-parse --short HEAD) $(date -u +%FT%TZ)" >> $W/ab.log
$L .venv/bin/python $W/ab.py inspyrenet 0 3 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
$L .venv/bin/python $W/ab.py inspyrenet 0 15 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
rm -rf $TMPDIR
