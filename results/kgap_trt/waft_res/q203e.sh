#!/bin/bash
# LOG 203 step e: HRNet w48 whole call with the rebuilt halo_conv (C = 48: residual in registers), after rows only
# (before rows: hrnet_halo/ab.jsonl, LOG 201; the non-halo code is unchanged).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q203e; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
for ref in hrnet-w48 hrnet-w48-384 hrnet-w32; do
  EXTRA=halo_conv $L .venv/bin/python results/kgap_trt/hrnet_halo/ab.py 1080 1920 $ref < /dev/null 2>&1 | grep "^{\|Error"
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q203e
