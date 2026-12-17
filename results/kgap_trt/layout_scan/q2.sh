#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_lscan2; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/layout_scan
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader) census.py, eager kernels" >> $W/census.log
while read -r ref h w; do
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/census.py $ref $h $w < /dev/null 2>&1 | grep "^ROW" | cut -c5- >> $W/census.jsonl || echo "{\"ref\": \"$ref\", \"error\": \"timeout/crash\"}" >> $W/census.jsonl
done < $W/refs2.txt
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_lscan2
