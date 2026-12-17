#!/bin/bash
# GPU goldens after the dedup pass 2: HostCopies/to_device shared (sam2, sam3, edgetam video paths), TIPSv2 runners
# as DINOv2 subclasses (tipsv2 + dinov2), IgevMetal mixin (MPS only; CUDA stereo paths unchanged: one family checked)
set -x
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
$G timeout 1800 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "tipsv2 or dinov2-vitb14 or dinov2-vits14-reg or dinov2-vitg14"
$G timeout 2400 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "sam2 or sam3 or edgetam"
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "great-igev-sceneflow or mocha-v1-sceneflow"
