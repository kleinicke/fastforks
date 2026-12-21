#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q114; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/retinaface_leaky
REF=$(grep '^id = ' src/fastforks/interpolation/models/film/card.toml | head -1 | cut -d'"' -f2)
$L .venv/bin/python results/kgap_trt/gap_scan2/prof.py $REF < /dev/null 2>&1 | grep -v USDT > $W/prof_film.log
rm -rf $TMPDIR
