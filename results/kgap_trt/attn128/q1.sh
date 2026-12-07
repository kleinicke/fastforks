#!/bin/bash
# LOG 206: attn128 fuzz (9 seeds), whole-call A/B of ben2 (before = + swin_attn, after = + swin_attn,attn128), ben2 goldens. One capped unit; GPU steps via gpulock-low, < 3 min each.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qa128; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/attn128
H="## $(git rev-parse --short=9 HEAD) + uncommitted attn128@$(grep build_id src/fastforks/kernels/attn128/manifest.toml | cut -d'"' -f2) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/fuzz.log
FASTFORKS_FUZZ_SEEDS=9 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "attn128" -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | tail -12 >> $W/fuzz.log
echo "$H" >> $W/ab.log
for ex in swin_attn swin_attn,attn128; do
  EXTRA=$ex $L .venv/bin/python $W/ab.py 1080 1920 ben2 < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -3 >> $W/ab.log
done
echo "$H" >> $W/golden.log
for sg in swin_attn swin_attn,attn128; do
  echo "REF=ben2 SEGON=$sg" >> $W/golden.log
  SEGON=$sg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and ben2 and kernels" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "segon|bound|err|PASS|FAIL|passed|failed|Error" | tail -12 >> $W/golden.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qa128 /home/florian/.cache/ff_r5_tmp/attn128_ab
echo done >> $W/golden.log
