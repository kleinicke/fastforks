#!/bin/bash
# LOG 207: targeted tests (GPU: vitpose stream + pose graphs, plain and with flash_hacc,cudnn_hacc; CPU light rule tests).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qvh6; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
G=$PWD/results/kgap2/graphenv:
SEG=:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vitpose_hacc
echo "## $(git rev-parse --short=9 HEAD) + uncommitted vitpose $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/tests.log
for sg in "" flash_hacc,cudnn_hacc; do
  echo "GPU SEGON=$sg" >> $W/tests.log
  SEGON=$sg PYTHONPATH=$G$PWD/src$SEG $L .venv/bin/python -m pytest tests/test_vitpose_stream.py tests/test_pose_graphs.py -k "vitpose" -m gpu --slow -p segon \
    -p no:cacheprovider -v < /dev/null 2>&1 | grep -E "PASS|FAIL|ERROR|passed|failed|skipped" | tail -20 >> $W/tests.log
done
echo "CPU light" >> $W/tests.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py tests/test_pose_heatmap_decode.py \
  -p no:cacheprovider -q < /dev/null 2>&1 | tail -4 >> $W/tests.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qvh6
echo done >> $W/tests.log
