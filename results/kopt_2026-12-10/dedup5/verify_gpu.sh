#!/bin/bash
# GPU goldens + GPU unit tests of the flow families after the SEA-RAFT module / coords_grid unification into flow/_raft.py
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
for k in sea-raft flowseek recover "raft and not stereo" megaflow memflow; do
  echo "== goldens $k $(date +%T)"
  $G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "$k" 2>&1 | grep -E "PASS|FAIL|ERROR|passed|failed|skipped"
done
echo "== gpu unit tests $(date +%T)"
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider -m gpu tests/test_flow_flowseek.py tests/test_flow_sea_raft.py tests/test_flow_recover.py tests/test_flow_raft.py tests/test_flow_memflow.py tests/test_metal_flow_kernels.py 2>&1 | grep -E "FAIL|ERROR|passed|failed"
$G timeout 600 .venv/bin/python -m pytest -v -p no:cacheprovider "tests/test_kernel_fuzz.py::test_raft_flow" 2>&1 | grep -E "FAIL|ERROR|passed|failed"
echo "== done $(date +%T)"
