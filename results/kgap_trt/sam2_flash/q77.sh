#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q77; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="timeout 175 /home/florian/projects/shared/bin/gpulock-low"
D=results/kgap_trt/sam2_flash
: > $D/golden.log
for r in sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large vitmatte-s vitmatte-b depthfm-v1 marigold-depth-v1-1 marigold-normals-lcm-v0-1 stablenormal-turbo lotus-normal-d-v1-1 lotus-normal-g-v1-1; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -E "PASSED|FAILED|SKIPPED|ERROR|Error|assert|FAIL" | head -12 >> $D/golden.log
  echo "$r rc=${PIPESTATUS[0]}" >> $D/golden.log
done
.venv/bin/python -m pytest tests/test_golden.py -m "not gpu" -p no:cacheprovider -q -k "kernels_validated and (sam2 or vitmatte or depthfm or marigold or stablenormal or lotus)" < /dev/null 2>&1 | tail -5 >> $D/golden.log
rm -rf $TMPDIR
