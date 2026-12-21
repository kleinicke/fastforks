#!/bin/bash
# lvface rows at the committed state (kernels with the admitted graph), compile and portable for reference
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
L="--sides lib --force --prefix /home/florian/projects/shared/bin/gpulock-low --timeout 900"
$P tools/speed_check.py run --out results/kgap2/speed_lvface.jsonl --only lvface-t lvface-s lvface-b lvface-l --modes portable compile kernels $L
