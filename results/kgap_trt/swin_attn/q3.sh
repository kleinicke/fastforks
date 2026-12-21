#!/bin/bash
# LOG 205: GPU fuzz test of swin_attn (9 seeds) + GPU goldens (kernels) of ben2 / birefnet / rmbg-2.0 / inspyrenet, card libs vs + swin_attn (segon plugin prints error + bound).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qsw3; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_attn
H="## $(git rev-parse --short=9 HEAD) + uncommitted swin_attn@b555019b2ea8 $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/fuzz.log
FASTFORKS_FUZZ_SEEDS=9 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "swin_attn" -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | tail -15 >> $W/fuzz.log
echo "$H" >> $W/golden.log
for ref in ben2 birefnet rmbg inspyrenet; do
  for sg in "" swin_attn; do
    echo "REF=$ref SEGON=$sg" >> $W/golden.log
    SEGON=$sg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and $ref and kernels" -m gpu --slow -p segon \
      -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "segon|bound|err|PASS|FAIL|passed|failed|Error" | tail -12 >> $W/golden.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qsw3
echo done >> $W/golden.log
