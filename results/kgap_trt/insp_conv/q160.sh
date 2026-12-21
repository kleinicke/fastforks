#!/bin/bash
# O49: per-module peak of nhwc.py variants (mem.py).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q160; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
echo "## q160 $(git rev-parse --short HEAD) $(date -u +%FT%TZ)" >> $W/mem.log
for v in 0 7; do $L .venv/bin/python $W/mem.py inspyrenet $v < /dev/null 2>&1 | grep -v USDT >> $W/mem.log; done
rm -rf $TMPDIR
