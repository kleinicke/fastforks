#!/bin/bash
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vmab FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
mkdir -p $TMPDIR
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src:$PWD
for r in 1 2; do for v in new old; do for m in romav1; do
 if [ $v = old ]; then export FF_NOPAD=1; else unset FF_NOPAD; fi
 .venv/bin/python tools/speed_check.py run --out results/kgap_trt/final/padab_roma_$v.jsonl --only $m --modes kernels --sides lib --no-profile --force --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 600" --timeout 700 2>&1 | grep -v '^{' | tail -1
done; done; done
echo DONE
