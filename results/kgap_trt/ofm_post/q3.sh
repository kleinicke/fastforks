#!/bin/bash
# build mask_up, exactness/speed bench, fuzz test, goldens with SEGON=mask_up
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_kgap2ofm3; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_post
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
.venv/bin/python tools/build_kernels.py mask_up --cuda-home $CH --jobs 4 > $W/build.log 2>&1 || { echo BUILD FAILED >> $W/build.log; exit 1; }
echo "## $(git rev-parse --short=9 HEAD) + mask_up final $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
$L .venv/bin/python $W/sig0.py >> $W/mb0.log 2>&1
$L .venv/bin/python $W/mb0.py oneformer-swinl-ade20k sweep >> $W/mb0.log 2>&1
echo "## fuzz $(date '+%F %T')" > $W/tests.log
FASTFORKS_FUZZ_SEEDS=6 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k mask_up -m gpu -p no:cacheprovider -v >> $W/tests.log 2>&1
echo "## goldens SEGON=mask_up $(date '+%F %T')" >> $W/tests.log
SEGON=mask_up $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and oneformer" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_kgap2ofm3
