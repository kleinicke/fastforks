#!/bin/bash
# flowseek-t epilogue/resize A/B (kernels, 1080p), parts both/resize/block
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q116; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_epi
$L .venv/bin/python $W/ab.py flowseek-t:1080x1920 both < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
$L .venv/bin/python $W/ab.py flowseek-t:1080x1920 resize block < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
rm -rf $TMPDIR
