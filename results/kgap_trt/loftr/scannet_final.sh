#!/bin/bash
# ScanNet-1500 LoFTR Indoor: kernels of the working tree (fvm backbone + position-major fine + float16 coarse GEMM)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
W=$HOME/.cache/ff_r5_tmp/loftr_scannet
for s in 0 500 1000; do
  bash results/kgap_trt/ocr_v5rec/env.sh sc results/kgap_trt/loftr/scannet.py infer $W/kernels_final kernels $s $((s + 500))
done
systemd-run --user --wait --pipe --quiet -p MemoryMax=8G --working-directory=$PWD -E PYTHONPATH=$PWD/tools:$PWD/src \
  .venv/bin/python results/kgap_trt/loftr/scannet.py score $W/kernels_final < /dev/null
