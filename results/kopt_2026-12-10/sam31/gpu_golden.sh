#!/bin/bash
# sam3.1@1 GPU goldens (portable + kernels), recorded into golden.toml [validated]
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
/home/florian/projects/shared/bin/gpulock timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider --record tests/test_golden.py::test_gpu -k "sam3.1" 2>&1 | grep -E "PASS|FAIL|ERROR|^E |passed|failed|skipped"
