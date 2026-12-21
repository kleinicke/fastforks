#!/bin/bash
# gimm-vfi kernels with cudnn_hacc encoders: A/B (ab.py; base = the convs back on cuDNN), goldens, then re-record.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q134; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_enc
G=("tests/test_golden.py::test_gpu[gimm-vfi-r@1-kernels]" "tests/test_golden.py::test_gpu[gimm-vfi-r-p@1-kernels]")
$L .venv/bin/python $W/ab.py gimm-vfi-r:1080x1920 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
echo "## check" >> $W/golden.log
$L .venv/bin/python -m pytest "${G[@]}" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
echo "## record" >> $W/golden.log
$L .venv/bin/python -m pytest "${G[@]}" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
rm -rf $TMPDIR
