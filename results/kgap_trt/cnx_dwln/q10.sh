#!/bin/bash
# LOG 210: memfof A/B (EXTRA=dw_conv), GPU goldens with / without SEGON=dw_conv (dinov3_convnext, memfof, flowseek), CPU rule tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq10; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/gated_models/dinov3
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/cnx_dwln
echo "## $(git rev-parse --short=9 HEAD) + uncommitted memfof refine blocks on dw7_layer_norm $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for a in "memfof 1080 1920" "memfof 540 960"; do
  set -- $a
  for lab in before after; do
    if [ $lab = before ]; then E=; else E=dw_conv; fi
    LABEL=$lab EXTRA=$E PYTHONPATH=$G:$PWD/src $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab.log
  done
done
echo done >> $W/ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$G:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
for fam in dinov3-convnext memfof flowseek; do
  for seg in "" dw_conv; do
    echo "## [$fam] SEGON=$seg $(git rev-parse --short=9 HEAD) + uncommitted $(date '+%F %T')" >> $W/golden.log
    SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and $fam" -m gpu --slow -p segon \
      -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
  done
done
echo done >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py -p no:cacheprovider -q < /dev/null > $W/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq10
