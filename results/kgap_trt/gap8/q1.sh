#!/bin/bash
# LOG 211: rtmw-x-384 depthwise convs on dw_conv (same bits) and the pad_conv fused precise convs, both gated on the
# card's libs (none lists them). A/B (protocol, ab.py), goldens rtmw / memfof per gate, CPU rule tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gap8q1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap8
A=results/kgap_trt/cnx_dwln/ab.py
echo "## $(git rev-parse --short=9 HEAD) + uncommitted rtmpose libs gates $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for lab in before:none dw:dw_conv pc:pad_conv both:dw_conv,pad_conv; do
  E=${lab#*:}; [ "$E" = none ] && E=
  LABEL=${lab%%:*} EXTRA=$E PYTHONPATH=$G:$PWD/src $L .venv/bin/python $A 1080 1920 rtmw-x-384 < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab.log
done
echo done >> $W/ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$G:$PWD/src:$PWD/$W
for x in "rtmw:" "rtmw:dw_conv" "rtmw:pad_conv" "rtmw:dw_conv,pad_conv" "memfof:" "memfof:pad_conv"; do
  fam=${x%%:*} seg=${x#*:}
  echo "## [$fam] SEGON=$seg $(git rev-parse --short=9 HEAD) + uncommitted $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and $fam" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|ERRORS\|PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
done
echo done >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py -p no:cacheprovider -q < /dev/null > $W/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap8q1
