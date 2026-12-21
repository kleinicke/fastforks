#!/bin/bash
# GPU goldens (kernels mode): IGEV blocks deduped into shared/cnn_kernels/igev.py (7 stereo families) and the classifier
# graph_sized change (default env and the graph-admitting runtime results/kgap2/graphenv)
set -x
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
CLS="deit or augreg2 or dinov2_vitl14_lc or falconsai or swin_base or davit or fastvit or repvit or efficientvit_b2 or coatnet or shvit"
$G timeout 2400 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and (igev or monster or mocha)"
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and ($CLS)"
unset PYTORCH_ALLOC_CONF
PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv $G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and ($CLS)"
