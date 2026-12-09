#!/bin/bash
# verify: SAM prompt nets from shared (sam, sam_hq, efficientvit_sam), Sapiens2 normal on the segmentation backbone,
# mm-grounding-dino-tiny kernels golden in detail
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
echo "== cpu tests $(date +%T)"
.venv/bin/python -m pytest -v -p no:cacheprovider tests/test_mobile_sam.py tests/test_sam_attention.py tests/test_depth_sapiens2_normal.py tests/test_pose_sapiens2.py tests/test_segmentation_sapiens2.py 2>&1 | grep -E "FAIL|ERROR|passed|failed"
echo "== goldens $(date +%T)"
$G timeout 2400 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_golden.py::test_gpu -k "(kernels or portable) and (sam-vit or sam-hq or efficientvit-sam or sapiens2 or mm-grounding-dino-tiny)" 2>&1 | grep -vE "PASSED|^$"
echo "== done $(date +%T)"
