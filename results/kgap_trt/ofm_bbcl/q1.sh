#!/bin/bash
# fuzz maskformer + rules
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmbbcl; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_bbcl
echo "## fuzz maskformer $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
$L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k maskformer --slow -m gpu -p no:cacheprovider -v >> $W/tests.log 2>&1
echo "## rules $(date '+%F %T')" >> $W/tests.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_testuser_fixes*.py tests/test_review*.py -p no:cacheprovider -q >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmbbcl
