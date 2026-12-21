#!/bin/bash
# verify: shared FastViT pos_table (offset 0 -> by size) replaces the family interpolate_pos overrides
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
echo "== cpu tests $(date +%T)"
.venv/bin/python -m pytest -v -p no:cacheprovider tests/test_dinov2_stream.py tests/test_megaflow_rope.py tests/test_multiview_anysplat.py tests/test_multiview_pi3.py tests/test_multiview_vggt_compile.py tests/test_fast_vit_pos.py 2>&1 | grep -E "PASS|FAIL|ERROR|passed|failed" | grep -v PASSED
echo "== goldens $(date +%T)"
$G timeout 3000 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_golden.py::test_gpu -k "(kernels or portable) and (dinov2 or vggt or pi3 or anysplat or megaflow or unidepth or unik3d)" 2>&1 | grep -E "PASS|FAIL|ERROR|SKIP|passed|failed"
echo "== done $(date +%T)"
