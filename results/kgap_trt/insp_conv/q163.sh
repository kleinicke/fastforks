#!/bin/bash
# O49: shipped Kernels.paa_nhwc A/B (abm.py), inspyrenet goldens, CPU tests.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q163; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
echo "## q163 $(git rev-parse --short HEAD)+worktree $(date -u +%FT%TZ) RTX 5060 Ti, 1080x1920 input" >> $W/abm.log
for r in inspyrenet inspyrenet-fast; do for p in 0 1 0 1; do
  PAA=$p $L .venv/bin/python $W/abm.py $r < /dev/null 2>&1 | grep -v USDT >> $W/abm.log
done; done
g() {
  echo "## q163 goldens $1" >> $W/golden.log
  $L .venv/bin/python -m pytest tests/test_golden.py -k "inspyrenet" -m gpu --slow $2 -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "PASS\|FAIL\|Error\|passed\|failed" | tail -40 >> $W/golden.log
}
g check ""
if tail -1 $W/golden.log | grep -q failed; then g record --record; g after ""; fi
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_matting_inspyrenet.py tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > $W/cpu_tests.log
rm -rf $TMPDIR
