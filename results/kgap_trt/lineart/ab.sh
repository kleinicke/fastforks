#!/bin/bash
# before = `git archive ${BEFORE:-HEAD} src`, after = the working tree; usage: TAG=.. ab.sh REF H W [REF H W ...]
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=${D:-$PWD/results/kgap_trt/lineart} PY=${PY:-results/kgap_trt/lineart/ab.py} B=$HOME/.cache/ff_r5_tmp/before_la O=$HOME/.cache/ff_r5_tmp/la_out
rm -rf $B && mkdir -p $B $O && git archive ${BEFORE:-HEAD} src/fastforks | tar -x -C $B
while [ $# -ge 3 ]; do
  ref=$1 h=$2 w=$3; shift 3
  SRC=$B/src bash results/kgap_trt/ocr_v5rec/env.sh lab $PY $ref $h $w $O/${ref}_${h}x${w}_before.pt | grep '^{' | sed 's/^{/{"side": "before", /' >> $D/ab_${TAG}.jsonl
  bash results/kgap_trt/ocr_v5rec/env.sh laa $PY $ref $h $w $O/${ref}_${h}x${w}_after.pt | grep '^{' | sed 's/^{/{"side": "after", /' >> $D/ab_${TAG}.jsonl
  bash results/kgap_trt/ocr_v5rec/env.sh lac ${CMP:-results/kgap_trt/lineart/cmp.py} $O/${ref}_${h}x${w}_before.pt $O/${ref}_${h}x${w}_after.pt | grep vs >> $D/ab_${TAG}_exact.log
done
rm -rf $B
