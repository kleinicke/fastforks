#!/bin/bash
# RTMPose / RTMO / RTMW / DWPose kernels without the fp32 copies at load: goldens, then the speed floor rows
set -x
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
R=results/kopt_2026-12-09/loadcopy
cd $V
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G=/home/florian/projects/shared/bin/gpulock
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "rtmpose or rtmo or rtmw or dwpose"
rm -f $R/speed_after.jsonl
OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native .venv/bin/python tools/speed_check.py run --out $R/speed_after.jsonl --modes kernels --only dwpose-l dwpose-l-384 dwpose-m dwpose-s dwpose-t rtmo-l rtmo-m rtmo-s rtmo-t rtmpose-l rtmpose-l-384 rtmpose-l-halpe26 rtmpose-l-halpe26-384 rtmpose-m rtmpose-m-384 rtmpose-m-ap10k rtmpose-m-face6 rtmpose-m-halpe26 rtmpose-m-halpe26-384 rtmpose-m-hand5 rtmpose-s rtmpose-s-face6 rtmpose-s-halpe26 rtmpose-t rtmpose-t-face6 rtmpose-t-halpe26 rtmpose-x-halpe26-384 rtmw-l rtmw-l-384 rtmw-m rtmw-x rtmw-x-384 --prefix "$G timeout 300" --check
