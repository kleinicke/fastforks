#!/bin/bash
# after the OCR re-measure: gem-x-body kernels profile at 360x640 and 1080x1920 (TRT row: network on person crops only)
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
for hw in "360 640" "1080 1920"; do
  bash results/kgap_trt/ocr_v5rec/env.sh gemxprof results/kgap_trt/rescan/prof.py gem-x-body kernels $hw 30
done
echo GEMX_DONE
