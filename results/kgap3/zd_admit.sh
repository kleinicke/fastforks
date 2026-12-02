#!/bin/bash
# zipdepth-base kernels: eager vs graph on the _TORCH_214_NATIVE host runtime (native allocator, OMP 4, 1 torch thread)
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
unset PYTORCH_ALLOC_CONF; export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
for hw in "518 770" "994 1482"; do
  PYTHONPATH=$PWD/src:$PWD timeout 280 $P results/kgap/graph_admit.py depth zipdepth-base $hw --out results/kgap3/zipdepth_graph_admit.jsonl | cut -c1-400
done
