#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q65; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/m3d_ln
L=/home/florian/projects/shared/bin/gpulock-low
$L timeout 175 .venv/bin/python $D/ab_proc.py 994 1482 < /dev/null > $D/ab_proc.log 2>&1; echo "rc=$?" >> $D/ab_proc.log
$L timeout 175 .venv/bin/python $D/ops6.py metric3d-vit-large 994 1482 copy_,contiguous,clone,cat,to,_to_copy < /dev/null > $D/ops.log 2>&1; echo "rc=$?" >> $D/ops.log
rm -rf $TMPDIR
