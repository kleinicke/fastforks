#!/bin/bash
# final locotrack rows at the committed state: kernels (s, b) and compile (b; s was measured today at 80e4cefd4)
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
L="--sides lib --force --prefix /home/florian/projects/shared/bin/gpulock-low --timeout 900"
$P tools/speed_check.py run --out results/kgap2/speed_loco_final.jsonl --only locotrack-s locotrack-b --modes kernels $L
$P tools/speed_check.py run --out results/kgap2/speed_loco_final.jsonl --only locotrack-b --modes compile $L
