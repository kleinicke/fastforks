#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_rcxq1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rcx_dwln
echo "## A/B $(git rev-parse --short=9 HEAD)+wip $(date '+%F %T')" >> $W/ab.log
for r in recover-cx recover-rn recover-mn; do
  for hw in "1080 1920" "540 960"; do
    for e in "" "dw_conv"; do
      [ $r != recover-cx ] && [ "$hw" = "540 960" ] && continue
      EXTRA=$e $L .venv/bin/python $W/ab.py $hw $r < /dev/null 2>&1 | grep "^{" >> $W/ab.log
    done
  done
done
echo "## GPU goldens SEGON=dw_conv $(git rev-parse --short=9 HEAD)+wip $(date '+%F %T')" >> $W/golden.log
SEGON=dw_conv $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and recover" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
echo "## test_flow_recover (GPU) SEGON=dw_conv" >> $W/golden.log
SEGON=dw_conv $L .venv/bin/python -m pytest tests/test_flow_recover.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
echo "## CPU tests $(date '+%F %T')" >> $W/cpu_tests.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py \
  tests/test_docs.py tests/test_cards.py tests/test_flow_recover.py "tests/test_golden.py::test_kernels_validated" \
  -p no:cacheprovider -q < /dev/null 2>&1 | tail -40 >> $W/cpu_tests.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_rcxq1
echo done >> $W/golden.log
