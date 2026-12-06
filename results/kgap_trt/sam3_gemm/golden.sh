#!/bin/bash
# sam3 GPU golden (no record) of the working tree; run in a capped unit: systemd-run --user --wait -p MemoryMax=20G bash golden.sh
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_s3gold; mkdir -p "$TMPDIR"
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python -m pytest tests/test_golden.py::test_gpu -k "sam3 and not sam3d" -m gpu --slow -p no:cacheprovider -v -rA < /dev/null 2>&1 | grep -vE "USDT|^$" | tail -40 || true
rm -rf "$HOME/.cache/ff_r5_tmp/tmp_s3gold"
