#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
$P results/xfeat_kspeed/alts.py
$P results/xfeat_kspeed/alts.py --bench-first
TORCH_CUDNN_V8_API_DISABLED=1 $P results/xfeat_kspeed/alts.py
TORCH_CUDNN_V8_API_DISABLED=1 $P results/xfeat_kspeed/alts.py --bench-first
