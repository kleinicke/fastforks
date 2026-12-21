#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_tapcl1; mkdir -p $TMPDIR
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/tapir_cl
echo "## ab $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/ab.log
for r in tapir bootstapir; do
$L .venv/bin/python $W/ab.py $r 480 854 --out $W/ab.jsonl base,cl_h1,cl_h2,cl_h3,cl_h12,cl_h13,cl_h23,cl_cost,base < /dev/null 2>&1 | grep "^{\|Error\|error" >> $W/ab.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_tapcl1
