#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
L=/home/florian/projects/shared/bin/gpulock-low
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q70; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/sam2_gap
$L timeout 175 .venv/bin/python $D/prof.py sam2.1-hiera-tiny:1024x1024 edgetam:1024x1024 < /dev/null > $D/prof_new.log 2>&1; echo "rc=$?" >> $D/prof_new.log
rm -rf $TMPDIR
