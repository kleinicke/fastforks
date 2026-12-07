#!/bin/bash
# LOG 209 GPU goldens (kernels mode) without / with dw_conv on the cards (SEGON), per family.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq7; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/cnx_dwln
for fam in "convnext and not convnextv2 and not dinov3 and not features" convnextv2 wd-convnext "features and convnext_base" flowseek; do
  for seg in "" dw_conv; do
    echo "## [$fam] SEGON=$seg $(git rev-parse --short=9 HEAD) + uncommitted $(date '+%F %T')" >> $W/golden.log
    SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and $fam" -m gpu --slow -p segon \
      -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq7
echo done >> $W/golden.log
