#!/bin/bash
# verify: SAM-HQ on SAM's encoders (E), mocha motion encoder (D), shared rope_swap/qk_rotate (G), core Model._frame (F)
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
echo "== goldens $(date +%T)"
$G timeout 3000 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_golden.py::test_gpu -k "(kernels or portable) and (sam-hq-vit-b or sam-vit-b or mocha or vggt-1b or vggt-omega or pi3 or anysplat or megaflow or cotracker3 or tapnext or matanyone or hiera-tiny or depthsplat or mvsplat or resplat)"
echo "== done $(date +%T)"
