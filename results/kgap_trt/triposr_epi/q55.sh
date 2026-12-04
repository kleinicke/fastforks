#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q55; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/triposr_epi
git diff HEAD -- src/fastforks/multiview/models/triposr/ > $D/change.diff
git rev-parse HEAD > $D/commit.txt
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $D/ab_proc.py < /dev/null 2>&1 | grep -v USDT > $D/ab_proc.log; echo "rc=$?" >> $D/ab_proc.log
FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1 /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python -m pytest -p no:cacheprovider -v -rfE -m gpu --slow "tests/test_golden.py::test_gpu[triposr@1-kernels]" < /dev/null > $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
rm -rf $TMPDIR
df -h / | tail -1 >> $D/golden.log
