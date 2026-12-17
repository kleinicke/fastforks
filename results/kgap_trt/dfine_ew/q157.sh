#!/bin/bash
# O48 TF32 heads (shipped switch, whole forward in tf32_matmul): speed A B A B processes; COCO-500 old/new; goldens; CPU.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q157; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
echo "# q157: shipped tf32_heads switch (TF32_HEADS=0 off / 1 on)" >> $W/tf32.log
for t in 0 1 0 1; do
  TF32_HEADS=$t $L .venv/bin/python $W/tf32.py dfine-n-coco:800x1344 dfine-s-coco:800x1344 rtdetrv4-s-coco:800x1344 deim-m-coco:800x1344 dfine-x-coco:800x1344 < /dev/null 2>&1 | grep "^TF32" >> $W/tf32.log
  TF32_HEADS=$t $L .venv/bin/python $W/tf32.py rtdetrv2-s-coco:800x1344 rtdetrv2-m-coco:800x1344 rtdetrv2-x-coco:800x1344 < /dev/null 2>&1 | grep "^TF32" >> $W/tf32.log
done
for t in 0 1; do
  O=$HOME/.cache/ff_r5_tmp/coco_q157_$t; mkdir -p $O
  for i in 1 2 3 4 5 6 7 8 9; do
    TF32_HEADS=$t $L .venv/bin/python $W/evrun.py run --task detection --every 10 --budget 140 --models dfine-s-coco,deim-m-coco,rtdetrv2-s-coco --tiers kernels --out $O < /dev/null > /dev/null 2>&1
  done
  echo "## q157 COCO-500 TF32_HEADS=$t" >> $W/coco.log
  .venv/bin/python tools/eval_coco.py summarize --out $O 2>&1 | grep "^| detection" >> $W/coco.log
  rm -rf $O
done
K="dfine or deim or rtdetrv4 or rtdetrv2"
g() {
  echo "## q157 goldens $1 (TF32 heads)" >> $W/golden.log
  FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1 \
  $L .venv/bin/python -m pytest tests/test_golden.py -k "$K" -m gpu --slow $2 -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "FAIL\|passed\|failed" | tail -40 >> $W/golden.log
}
g check ""
if tail -1 $W/golden.log | grep -q failed; then g record --record; g after ""; fi
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_detection_models.py tests/test_detr_ops.py tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py $(ls tests/test_*half*.py 2>/dev/null) -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > $W/cpu_tests_o48.log
rm -rf $TMPDIR
