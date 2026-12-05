#!/bin/bash
# ScanNet-1500 LoFTR Indoor: portable (validation of scannet.py vs the 2026-11-18 row), kernels before (HEAD) and after (working tree)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
W=$HOME/.cache/ff_r5_tmp/loftr_scannet B=$HOME/.cache/ff_r5_tmp/before_sc
rm -rf $B && mkdir -p $B $W && git archive HEAD src/fastforks | tar -x -C $B
for run in "portable portable -" "kernels_before kernels $B/src" "kernels_after kernels -"; do
  set -- $run
  for s in 0 500 1000; do
    if [ "$3" = "-" ]; then S=""; else S=$3; fi
    SRC=$S bash results/kgap_trt/ocr_v5rec/env.sh sc results/kgap_trt/loftr/scannet.py infer $W/$1 $2 $s $((s + 500))
  done
done
for t in portable kernels_before kernels_after; do
  systemd-run --user --wait --pipe --quiet -p MemoryMax=8G --working-directory=$PWD -E PYTHONPATH=$PWD/tools:$PWD/src \
    .venv/bin/python results/kgap_trt/loftr/scannet.py score $W/$t < /dev/null
done
rm -rf $B
