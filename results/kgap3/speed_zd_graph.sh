#!/bin/bash
# zipdepth-base kernels rows on the host runtime of the shipped graph profiles (native allocator, OMP 4, 1 torch thread)
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$PYTHONPATH:$PWD/results/kgap2/graphenv
L="--sides lib --force --prefix /home/florian/projects/shared/bin/gpulock-low --timeout 900"
$P tools/speed_check.py run --out results/kgap3/speed_zipdepth_graph.jsonl --only zipdepth-base --modes kernels $L
