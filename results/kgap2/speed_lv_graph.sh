#!/bin/bash
# lvface kernels rows on the host runtime of the shipped graph profiles (native allocator, OMP 4, 1 torch thread)
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$PYTHONPATH:$PWD/results/kgap2/graphenv
L="--sides lib --force --prefix /home/florian/projects/shared/bin/gpulock-low --timeout 900"
$P tools/speed_check.py run --out results/kgap2/speed_lvface_graph.jsonl --only lvface-t lvface-s lvface-b lvface-l --modes kernels compile $L
