#!/bin/bash
# LOG 205: swin_attn microbench of the kept kernel (mb1.log) + whole-call A/B (ab.py -> ab.log, ab.jsonl). One capped unit; GPU steps via gpulock-low, < 3 min each.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qsw2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_attn
H="## $(git rev-parse --short=9 HEAD) + uncommitted swin_attn@b555019b2ea8 $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/mb1.log
$L .venv/bin/python $W/mb.py < /dev/null 2>&1 | grep -v "Warn\|warn" >> $W/mb1.log
echo "$H" >> $W/ab.log
for ref in ben2 birefnet rmbg-2.0 inspyrenet; do
  for ex in "" swin_attn; do
    EXTRA=$ex $L .venv/bin/python $W/ab.py 1080 1920 $ref < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -3 >> $W/ab.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qsw2 /home/florian/.cache/ff_r5_tmp/swin_attn_ab
echo done >> $W/ab.log
