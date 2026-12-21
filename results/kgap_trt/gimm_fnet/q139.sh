#!/bin/bash
# gimm-vfi kernels O44 (RAFT encoders on the engine + reflect convs on cudnn_hacc): A/B, goldens (gimm + raft), record.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q139; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_fnet
G=("tests/test_golden.py::test_gpu[gimm-vfi-r@1-kernels]" "tests/test_golden.py::test_gpu[gimm-vfi-r-p@1-kernels]")
R=("tests/test_golden.py::test_gpu[raft-large@1-kernels]" "tests/test_golden.py::test_gpu[raft-small@1-kernels]")
echo "## O44 final (base = ENGINE_ENCODERS off, reflect convs on cudnn_hacc in both)" >> $W/ab.log
$L .venv/bin/python $W/ab.py gimm-vfi-r:1080x1920 gimm-vfi-r:544x960 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
echo "## check O44" >> $W/golden.log
$L .venv/bin/python -m pytest "${G[@]}" "${R[@]}" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
echo "## record" >> $W/golden.log
$L .venv/bin/python -m pytest "${G[@]}" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
echo "## check after record" >> $W/golden.log
$L .venv/bin/python -m pytest "${G[@]}" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
rm -rf $TMPDIR
