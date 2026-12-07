#!/bin/bash
# LOG 214: frame_attn fuzz (9 seeds), VDA goldens SEGON=frame_attn, targeted CPU tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vda2q3; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda2
H="## $(git rev-parse --short=9 HEAD) + uncommitted frame_attn@$(grep build_id src/fastforks/kernels/frame_attn/manifest.toml | cut -d'"' -f2) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/fuzz.log
FASTFORKS_FUZZ_SEEDS=9 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "frame_attn" -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | tail -14 >> $W/fuzz.log
echo "$H" >> $W/golden.log
SEGON=frame_attn $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and video" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "segon|bound|PASS|FAIL|passed|failed|Error|assert" | tail -16 >> $W/golden.log
echo done >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py tests/test_depth_video_depth_anything.py "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q < /dev/null > $W/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vda2q3
