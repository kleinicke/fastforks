#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
L=/home/florian/projects/shared/bin/gpulock-low
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q71; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/sam2_gap
$L timeout 175 .venv/bin/python $D/prof_attn.py edgetam sam2.1-hiera-tiny < /dev/null > $D/prof_attn.log 2>&1; echo "rc=$?" >> $D/prof_attn.log
rm -rf $TMPDIR
