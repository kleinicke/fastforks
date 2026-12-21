#!/bin/bash
# before/after A/B of PP-OCRv6 kernels (fvm_convs), protocol of ../ocr_v5rec/ab.py
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
D=$PWD/results/kgap_trt/ocr_v6
OLD="fastforks.ocr.models.ppocrv6.net=$D/old/net_55db64735.py,fastforks.ocr.models.ppocrv6.model=$D/old/model_55db64735.py"
for v in medium small tiny; do
  XENV=OLD_MODS OLD_MODS=$OLD bash results/kgap_trt/ocr_v5rec/env.sh v6b$v results/kgap_trt/ocr_v5rec/ab.py ppocrv6-$v@1 | sed 's/^{/{"side": "before", /' | grep '^{' >> $D/ab_2026-12-05.jsonl
  bash results/kgap_trt/ocr_v5rec/env.sh v6a$v results/kgap_trt/ocr_v5rec/ab.py ppocrv6-$v@1 | sed 's/^{/{"side": "after", /' | grep '^{' >> $D/ab_2026-12-05.jsonl
done
