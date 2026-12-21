#!/bin/bash
# fp16 NaN/inf re-audit at the current HEAD (after O60-O87 ocr_levels kernels); one gpulock-low capped unit per step.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=results/kgap_trt/ocr_fp16 OUT=results/kgap_trt/ocr_fp16/resweep_2026-12-06.jsonl
E=results/kgap_trt/ocr_v5rec/env.sh
for ref in ppocrv6-tiny ppocrv6-small ppocrv6-medium ppocrv5-mobile ppocrv5-server; do
  SWEEP_DTYPES=float16 XENV="SWEEP_DTYPES" bash $E fk $D/fp16_sweep.py $ref kernels $OUT | grep -E '^ROW|Error' | cut -c1-400
  for dt in float16 float32; do
    NOHOOK=1 SWEEP_DTYPES=$dt XENV="NOHOOK SWEEP_DTYPES" bash $E fp $D/fp16_sweep.py $ref portable $OUT | grep -E '^ROW|Error' | cut -c1-400
  done
done
for ref in ppocrv6-tiny ppocrv5-mobile; do
  for dt in float16 float32; do
    SWEEP_DTYPES=$dt XENV="SWEEP_DTYPES" bash $E fc $D/fp16_sweep.py $ref compiled $OUT | grep -E '^ROW|Error' | cut -c1-400
  done
done
echo QUEUE_DONE
