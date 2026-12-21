#!/bin/bash
# before/after A/B of the ppocrv5 kernels detector (protocol of ../ocr_v5rec/ab.py); usage: ab_queue.sh REF...
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=$PWD/results/kgap_trt/ocr_v5det
for ref in "$@"; do
  XENV=OLD_MODEL OLD_MODEL=$D/old/${OLD:-model_bbd8987e6.py} bash results/kgap_trt/ocr_v5rec/env.sh v5db results/kgap_trt/ocr_v5rec/ab.py $ref | sed 's/^{/{"side": "before", /' | grep -E '^\{|Error|error' >> $D/ab_${TAG:-2026-12-05}.jsonl
  bash results/kgap_trt/ocr_v5rec/env.sh v5da results/kgap_trt/ocr_v5rec/ab.py $ref | sed 's/^{/{"side": "after", /' | grep -E '^\{|Error|error' >> $D/ab_${TAG:-2026-12-05}.jsonl
done
