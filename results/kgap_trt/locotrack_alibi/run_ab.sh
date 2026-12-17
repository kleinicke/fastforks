#!/bin/bash
# locotrack ALiBi aligned-mask A/B, queued after the fp16 re-audit (one GPU process at a time)
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=$PWD/results/kgap_trt/locotrack_alibi PY=results/kgap_trt/locotrack_alibi/ab_track.py TAG=alibi \
  bash results/kgap_trt/lineart/ab.sh locotrack-b 480 854 locotrack-s 480 854
D=$PWD/results/kgap_trt/locotrack_alibi PY=results/kgap_trt/locotrack_alibi/ab_track.py TAG=alibi_rep \
  bash results/kgap_trt/lineart/ab.sh locotrack-b 480 854
echo AB_DONE
