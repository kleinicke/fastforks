#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q75; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="timeout 175 /home/florian/projects/shared/bin/gpulock-low"
D=results/kgap_trt/sam2_flash
$L .venv/bin/python -m pytest tests/test_flash_hacc.py -m gpu -p no:cacheprovider -v < /dev/null > $D/test_flash_hacc.log 2>&1; echo "rc=$?" >> $D/test_flash_hacc.log
$L .venv/bin/python $D/ab_flash.py sam2.1-hiera-tiny sam2.1-hiera-large < /dev/null > $D/ab_flash.log 2>&1; echo "rc=$?" >> $D/ab_flash.log
rm -rf $TMPDIR
