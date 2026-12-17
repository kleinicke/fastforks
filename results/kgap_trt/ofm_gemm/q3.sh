#!/bin/bash
# Swin vit_gemm / swin_attn: new layer test, swin_attn fuzz, goldens (card with vit_gemm, + swin_attn)
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmgemm3; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_gemm
echo "## fuzz $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
FASTFORKS_FUZZ_SEEDS=6 FASTFORKS_FUZZ_LOG=$PWD/$W/fuzz.jsonl $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "maskformer_swin or swin_attn" -m gpu -p no:cacheprovider -v --durations=5 >> $W/tests.log 2>&1
for s in "" swin_attn; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and (oneformer or mask2former)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
echo "## rules $(date "+%F %T")" >> $W/tests.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_testuser_fixes*.py tests/test_review*.py -p no:cacheprovider -q -x >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmgemm3
