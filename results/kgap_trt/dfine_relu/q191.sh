#!/bin/bash
# LOG 191: D-FINE ReLU conv rule. Goldens check, COCO-500 box mAP old vs new (dfine-x, dfine-l, rtdetrv4-l), CPU tests.
# Launch the whole script in one capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q191; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_relu
echo "## goldens check $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "dfine or deim or rtdetrv4" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "PASS\|FAIL\|Error\|passed\|failed\|assert" | tail -60 >> $W/golden.log
for v in old new; do
  O=$W/coco_$v; mkdir -p $O
  for i in 1 2 3 4 5 6; do
    DFINE_OLD=$([ $v = old ] && echo 1 || echo 0) $L .venv/bin/python $W/evrun.py run --task detection --every 10 --budget 140 \
      --models dfine-x-coco,dfine-l-coco,rtdetrv4-l-coco --tiers kernels --out $O < /dev/null 2>&1 | grep -v USDT | tail -3 >> $W/coco.log
  done
  .venv/bin/python tools/eval_coco.py summarize --out $O >> $W/coco.log 2>&1
done
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_detection_models.py tests/test_detr_ops.py tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > $W/cpu_tests.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q191
echo done >> $W/coco.log
