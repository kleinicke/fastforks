#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
L=/home/florian/projects/shared/bin/gpulock-low
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q72; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/sam2_gap
.venv/bin/python -m pytest tests/test_sam2_fused.py tests/test_contract.py tests/test_policy.py -m "not gpu" -p no:cacheprovider -q -x < /dev/null 2>&1 | tail -15 > $D/tests_cpu.log; echo "rc=${PIPESTATUS[0]}" >> $D/tests_cpu.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $D/golden.log
for r in sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large; do
  $L timeout 175 .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -E "PASSED|FAILED|ERROR|Error|assert|passed|failed" | tail -8 >> $D/golden.log; echo "$r rc=${PIPESTATUS[0]}" >> $D/golden.log
done
rm -rf $TMPDIR
