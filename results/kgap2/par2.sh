#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
R=results/kgap2/raw
for ref in locotrack-s locotrack-b; do
$P results/kgap2/loco_parity.py $ref kernels float16 cmp $R/${ref}_p32.pt $R/${ref}_k_before.pt
done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P results/kgap2/loco_mem.py locotrack-s fused
$P results/kgap2/loco_stages.py locotrack-s 480x854 kernels 2>&1 | grep -v USDT | grep "wall\|^ST\|^other"
