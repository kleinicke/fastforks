#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ab5 FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src:$PWD
mkdir -p $TMPDIR
D=../results/raw/2026-12-04_gap4
f=src/fastforks/interpolation/models/ema_vfi/model.py
cp $f $TMPDIR/model_head.py
for v in new2 new5 new2 new5; do
  cp $D/ema_model_$v.py $f
  for m in ema-vfi-small-t ema-vfi-t; do
    .venv/bin/python tools/speed_check.py run --out $D/ab5_$v.jsonl --only $m --modes kernels --sides lib --no-profile --force --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 600" --timeout 700 2>&1 | grep -v '^{' | tail -1
  done
done
cp $TMPDIR/model_head.py $f
echo DONE
