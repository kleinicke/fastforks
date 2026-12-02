#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
unset PYTORCH_ALLOC_CONF; export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4  # the _TORCH_214_NATIVE host runtime
for hw in "480 640" "112 112"; do for r in lvface-t lvface-s lvface-b lvface-l; do
  PYTHONPATH=$PWD/src:$PWD timeout 280 $P results/kgap/graph_admit.py retrieval $r $hw --out results/kgap2/lvface_graph_admit.jsonl | cut -c1-300
done; done
