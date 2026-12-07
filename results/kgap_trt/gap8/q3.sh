#!/bin/bash
# LOG 212: HRNet fuse-layer add / upsample-add chains + ReLU in one halo_conv `up_add` launch (gated, same bits).
# before = src with hrnet/model.py at HEAD (no fuse_add_chains), both with the new halo_conv build. A/B (ab.py),
# fuzz, goldens hrnet (SEGON=halo_conv), CPU rule tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=/home/florian/.cache/ff_r5_tmp/tmp_gap8q3
export TMPDIR=$T/tmp; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap8
A=results/kgap_trt/cnx_dwln/ab.py
B=$T/src_before
case "$B" in /home/florian/.cache/ff_r5_tmp/tmp_gap8q3/src_before) ;; *) echo "bad path $B"; exit 1;; esac
mkdir -p $B && cp -r src/. $B/ && git show HEAD:src/fastforks/pose/models/hrnet/model.py > $B/fastforks/pose/models/hrnet/model.py
echo "## $(git rev-parse --short=9 HEAD) + uncommitted up_add $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab3.log
for r in hrnet-w32-384 hrnet-w48-384; do
  LABEL=before EXTRA=halo_conv PYTHONPATH=$G:$B $L .venv/bin/python $A 1080 1920 $r < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab3.log
  LABEL=up_add EXTRA=halo_conv PYTHONPATH=$G:$PWD/src $L .venv/bin/python $A 1080 1920 $r < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab3.log
done
echo done >> $W/ab3.log
PYTHONPATH=$PWD/src $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "halo_conv" -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|Error\|passed\|failed\|assert" > $W/fuzz3.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$G:$PWD/src:$PWD/$W
echo "## [hrnet] SEGON=halo_conv $(git rev-parse --short=9 HEAD) + uncommitted up_add $(date '+%F %T')" >> $W/golden.log
SEGON=halo_conv $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and hrnet" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|ERRORS\|PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
echo done >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py -p no:cacheprovider -q < /dev/null > $W/cpu_tests3.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap8q3
