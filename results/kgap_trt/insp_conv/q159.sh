#!/bin/bash
# O49 prototype A/B: inspyrenet(-fast) context/decoder channels-last variants (nhwc.py).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q159; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
echo "## q159 $(git rev-parse --short HEAD) $(date -u +%FT%TZ)" >> $W/ab.log
$L .venv/bin/python $W/ab.py inspyrenet-fast 0 1 3 7 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
$L .venv/bin/python $W/ab.py inspyrenet 0 1 3 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
$L .venv/bin/python $W/ab.py inspyrenet 0 7 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
rm -rf $TMPDIR
