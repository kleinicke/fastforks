#!/bin/bash
# GroupNorm CL fuzz, 6 seeds
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmgncl; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_gncl
echo "## fuzz gn $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
FASTFORKS_FUZZ_SEEDS=6 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "maskformer_group_norm" -p no:cacheprovider -v --durations=3 >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmgncl
