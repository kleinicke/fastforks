#!/bin/bash
# LOG 210 DINOv3 ConvNeXt: dwconv + LayerNorm via dw_conv (EXTRA / SEGON = dw_conv) vs without: A/B + GPU goldens.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq9; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/gated_models/dinov3
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/cnx_dwln
echo "## $(git rev-parse --short=9 HEAD) + uncommitted dinov3_convnext wired to dw7_layer_norm $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for a in "dinov3-convnext-tiny 224 224" "dinov3-convnext-small 224 224" "dinov3-convnext-base 224 224" "dinov3-convnext-large 224 224" "dinov3-convnext-tiny 512 512" "dinov3-convnext-large 512 512"; do
  set -- $a
  for lab in before after; do
    if [ $lab = before ]; then E=; else E=dw_conv; fi
    LABEL=$lab EXTRA=$E PYTHONPATH=$G:$PWD/src $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab.log
  done
done
echo done >> $W/ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$G:$PWD/src
for seg in "" dw_conv; do
  echo "## [dinov3_convnext] SEGON=$seg $(git rev-parse --short=9 HEAD) + uncommitted $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and dinov3-convnext" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
done
echo done >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq9
