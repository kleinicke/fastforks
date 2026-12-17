#!/bin/bash
# usage: loco_par.sh  -- locotrack-s/-b kernels: HEAD (before) vs worktree (after) vs portable fp32 (kgap2 raw), then speed
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
R=results/kgap3/raw; K2=/home/florian/projects/experiments/017-fastforks-lib/wt-kgap2/results/kgap2/raw
for ref in ${REFS:-locotrack-b locotrack-s}; do
  [ -f $R/${ref}_k_head.pt ] || PYTHONPATH=$HOME/.cache/ff_r5_tmp/kgap3_head/src $P results/kgap3/loco_parity.py $ref kernels float16 save $R/${ref}_k_head.pt
  $P results/kgap3/loco_parity.py $ref kernels float16 cmp $R/${ref}_k_head.pt $K2/${ref}_p32.pt
done
