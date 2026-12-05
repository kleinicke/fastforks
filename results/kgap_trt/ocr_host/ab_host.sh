#!/bin/bash
# before/after A/B of the OCR host post-process, protocol of ../ocr_v5rec/ab.py: "before" = `git archive $BEFORE src`
# (default HEAD), "after" = the working tree; usage: [BEFORE=rev] [TAG=..] ab_host.sh REF...
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=$PWD/results/kgap_trt/ocr_host B=$HOME/.cache/ff_r5_tmp/before_src
rm -rf $B && mkdir -p $B && git archive ${BEFORE:-HEAD} src/fastforks | tar -x -C $B
for ref in "$@"; do
  SRC=$B/src bash results/kgap_trt/ocr_v5rec/env.sh hdb results/kgap_trt/ocr_v5rec/ab.py $ref | sed 's/^{/{"side": "before", /' | grep -E '^\{|Error|error' >> $D/ab_${TAG:-2026-12-05}.jsonl
  bash results/kgap_trt/ocr_v5rec/env.sh hda results/kgap_trt/ocr_v5rec/ab.py $ref | sed 's/^{/{"side": "after", /' | grep -E '^\{|Error|error' >> $D/ab_${TAG:-2026-12-05}.jsonl
done
rm -rf $B
