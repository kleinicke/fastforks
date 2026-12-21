#!/bin/bash
# LOG 213 A/B: VDA-s kernels before (HEAD src export) / after (dpt_fused head + encoder epilogues).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vdaq0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda
BASE=$HOME/.cache/ff_r5_tmp/vda_base
case "$BASE" in /home/florian/.cache/ff_r5_tmp/vda_base) ;; *) echo bad base; exit 1;; esac
mkdir -p $BASE && git archive HEAD src | tar -x -C $BASE
echo "## base $(git rev-parse --short=9 HEAD) + working tree $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab0.log
for v in base new; do
  if [ $v = base ]; then S=$BASE/src; else S=$PWD/src; fi
  for r in video-depth-anything-s video-depth-anything-metric-s; do
    echo "### $v $r 32x994x1482" >> $W/ab0.log
    PYTHONPATH=$PWD/results/kgap2/graphenv:$S $L .venv/bin/python results/kgap_trt/gap9/prof_vda.py $r 32 994 1482 $([ $v = new ] && [ $r = video-depth-anything-s ] && echo 40 || echo 0) $TMPDIR/$v-$r.pt < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab0.log
    echo "### $v $r 480x640 (one image)" >> $W/ab0.log
    PYTHONPATH=$PWD/results/kgap2/graphenv:$S $L .venv/bin/python results/kgap_trt/rescan/prof.py $r kernels 480 640 0 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab0.log
  done
done
for r in video-depth-anything-s video-depth-anything-metric-s; do
  .venv/bin/python $W/cmp.py $TMPDIR/base-$r.pt $TMPDIR/new-$r.pt >> $W/ab0.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vdaq0 /home/florian/.cache/ff_r5_tmp/vda_base
