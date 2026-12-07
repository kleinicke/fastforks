#!/bin/bash
# LOG 214 A/B: VDA kernels, frame_attn motion modules off (= HEAD path) / on (SEGON=frame_attn), same tree.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vda2q2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda2
echo "## $(git rev-parse --short=9 HEAD) + frame_attn wip $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for seg in off frame_attn frame_attn,torch_ln; do
  if [ $seg = off ]; then S=""; else S=$seg; fi
  for r in video-depth-anything-s video-depth-anything-metric-s; do
    [ $seg = frame_attn,torch_ln ] && [ $r = video-depth-anything-metric-s ] && continue
    echo "### SEGON=$seg $r 32x994x1482" >> $W/ab.log
    SEGON=$S $L .venv/bin/python $W/prof_vda_seg.py $r 32 994 1482 $([ $seg = frame_attn ] && [ $r = video-depth-anything-s ] && echo 30 || echo 0) $TMPDIR/$seg-$r.pt < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab.log
    [ $seg = frame_attn,torch_ln ] && continue
    echo "### SEGON=$seg $r 480x640 (one image)" >> $W/ab.log
    SEGON=$S $L .venv/bin/python results/kgap_trt/gap8/prof_seg.py $r kernels 480 640 0 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab.log
  done
done
for r in video-depth-anything-s video-depth-anything-metric-s; do
  .venv/bin/python results/kgap_trt/vda/cmp.py $TMPDIR/off-$r.pt $TMPDIR/frame_attn-$r.pt >> $W/ab.log 2>&1
done
.venv/bin/python results/kgap_trt/vda/cmp.py $TMPDIR/off-video-depth-anything-s.pt "$TMPDIR/frame_attn,torch_ln-video-depth-anything-s.pt" >> $W/ab.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vda2q2
