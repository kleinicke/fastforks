#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
for m in ${1:-kernels compile}; do
  PYTHONPATH=$PWD/src:$PWD timeout 400 $P results/kgap2/profile_kernels.py tracking locotrack-b 480x854 $m --top 40 --out results/kgap3/${2:-profile_loco_b.jsonl}
done
