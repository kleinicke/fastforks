#!/bin/bash
# usage: t.sh UNIT pytest-args...  (capped unit + gpulock-low, timeout 170 s)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
U=$1; shift
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_$U; mkdir -p $TMPDIR
export FASTFORKS_DATA=/home/florian/projects/data PYTHONPATH=$PWD/src FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
systemd-run --user --wait --pipe --quiet -p MemoryMax=20G --unit=ff-$U-$$ --working-directory=$PWD \
  -E TMPDIR -E FASTFORKS_GOLDEN_PATH -E FASTFORKS_DATA -E FASTFORKS_KERNEL_PATH -E PYTHONPATH \
  /home/florian/projects/shared/bin/gpulock-low timeout ${TMO:-170} .venv/bin/python -m pytest -p no:cacheprovider "$@" < /dev/null 2>&1 | grep -v USDT
rm -rf $TMPDIR
