#!/bin/bash
# speed_check rows (lib side, no profile) in one capped unit, one gpulock-low per worker. usage: OUT=.. MODES=".." sc.sh REF...
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vsc FASTFORKS_DATA=/home/florian/projects/data; mkdir -p $TMPDIR
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
systemd-run --user --wait --pipe --quiet -p MemoryMax=20G --unit=ff-vsc-$$ --working-directory=$PWD -E TMPDIR -E FASTFORKS_DATA -E FASTFORKS_KERNEL_PATH \
  .venv/bin/python tools/speed_check.py run --out ${OUT:?} --sides lib --force --no-profile --modes ${MODES:-kernels portable} \
  --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 300" --timeout 400 --only "$@" < /dev/null 2>&1 | grep -v USDT | tail -20
rm -rf $TMPDIR
