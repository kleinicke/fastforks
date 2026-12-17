#!/bin/bash
# frame_attn follow-up: build, then microbench HEAD snapshot (base) vs worktree (new)
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vda3q1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda3
.venv/bin/python tools/build_kernels.py frame_attn --cuda-home $CH --jobs 4 > $W/build.log 2>&1 || { echo BUILD FAILED >> $W/build.log; exit 1; }
git archive HEAD src | tar -x -C $TMPDIR
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb.log
for v in base new; do
  if [ $v = base ]; then S=$TMPDIR/src; else S=$PWD/src; fi
  echo "### $v (chunks 64 32 16 8 4 MB)" >> $W/mb.log
  PYTHONPATH=$PWD/results/kgap2/graphenv:$S $L .venv/bin/python $W/mb2.py video-depth-anything-s 994 1482 64 32 16 8 4 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-250 >> $W/mb.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vda3q1
