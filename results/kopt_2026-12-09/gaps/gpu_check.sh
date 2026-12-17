#!/bin/bash
# YOLOX / RTMDet kernels without the fp32 deepcopy at load: goldens, then the speed floor rows (graph host runtime)
set -x
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
R=results/kopt_2026-12-09/gaps
cd $V
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G=/home/florian/projects/shared/bin/gpulock
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "yolox or rtmdet"
rm -f $R/speed_after.jsonl
OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native .venv/bin/python tools/speed_check.py run --out $R/speed_after.jsonl --modes kernels --only rtmdet-tiny-coco rtmdet-s-coco rtmdet-m-coco rtmdet-l-coco rtmdet-x-coco rtmdet-nano-person rtmdet-m-person yolox-tiny yolox-s yolox-m yolox-l yolox-x --prefix "$G timeout 300" --check
