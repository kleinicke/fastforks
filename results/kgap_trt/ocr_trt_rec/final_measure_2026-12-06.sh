#!/bin/bash
# consolidated ppocr TRT-gap write-up: kernels full / det / rec / host at HEAD (same text_page 1080x1920 as RESULTS.md)
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
O=results/kgap_trt/ocr_trt_rec/final_2026-12-06.jsonl
C=$(git rev-parse --short HEAD)
for r in ppocrv6-tiny ppocrv6-small ppocrv6-medium ppocrv5-mobile ppocrv5-server; do
  bash results/kgap_trt/ocr_v5rec/env.sh ocrfin results/kgap_trt/ocr_v5rec/ab.py $r | grep '^{' \
    | sed "s/^{/{\"commit\": \"$C+wt\", \"gpu\": \"RTX 5060 Ti\", \"date\": \"2026-12-06\", /" >> $O
done
echo FIN_DONE
