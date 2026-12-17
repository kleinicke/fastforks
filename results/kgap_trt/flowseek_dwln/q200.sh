#!/bin/bash
# LOG 200: flowseek-t fused dwconv7 + LayerNorm (dw_conv, gated). Microbench, whole-call A/B (before = same tree without
# dw_conv), GPU goldens, test_flow_flowseek and the dw_conv fuzz tests on GPU.
# Launch in one capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q200; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_dwln
ALL=fvm_conv,cutlass_conv,fastbb
echo "## microbench $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/mb.log
for s in "135 240" "90 160"; do
  $L .venv/bin/python $W/mb.py $s < /dev/null 2>&1 | grep "ms\|vs" >> $W/mb.log
done
for hw in "1080 1920" "720 1280"; do
  for e in "" "dw_conv" "$ALL" "$ALL,dw_conv"; do
    EXTRA=$e $L .venv/bin/python $W/ab.py $hw flowseek-t < /dev/null 2>&1 | grep "^{" >> $W/ab.log
  done
done
for seg in dw_conv $ALL,dw_conv; do
  echo "## GPU goldens SEGON=$seg $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and flowseek" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
done
echo "## test_flow_flowseek (GPU) SEGON=dw_conv" >> $W/golden.log
SEGON=dw_conv $L .venv/bin/python -m pytest tests/test_flow_flowseek.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
echo "## test_kernel_fuzz dw (GPU)" >> $W/golden.log
FASTFORKS_FUZZ_SEEDS=6 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "dw_conv or dw7" -p no:cacheprovider -v --durations=3 \
  < /dev/null 2>&1 | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped\|s call" >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q200
echo done >> $W/golden.log
