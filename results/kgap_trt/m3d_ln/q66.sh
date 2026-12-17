#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
L=/home/florian/projects/shared/bin/gpulock-low
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q66; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
D=results/kgap_trt/m3d_ln
$L timeout 175 .venv/bin/python -m pytest -v -m gpu --slow -p no:cacheprovider "tests/test_golden.py::test_gpu[metric3d-vit-large@1-kernels]" tests/test_metric3d_fused_gru.py < /dev/null > $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
.venv/bin/python -m pytest -q -m "not gpu" -p no:cacheprovider tests/test_policy.py tests/test_contract.py tests/test_docs.py -k "metric3d or policy or docs" < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
rm -rf $TMPDIR
