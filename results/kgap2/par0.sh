#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
R=results/kgap2/raw
for ref in locotrack-s locotrack-b; do
$P results/kgap2/loco_parity.py $ref portable float32 save $R/${ref}_p32.pt
$P results/kgap2/loco_parity.py $ref kernels float16 save $R/${ref}_k_before.pt
$P results/kgap2/loco_parity.py $ref kernels float16 cmp $R/${ref}_p32.pt
done
