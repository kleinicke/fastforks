#!/bin/bash
# LOG 207 step 5 (final variant: patch conv on 4 channels-last channels): vitpose goldens at HEAD vs patch conv / fused lin (fp16 acc) / F.linear, with and without flash_hacc+cudnn_hacc; A/B of the patch variants.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qvh5; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
G=$PWD/results/kgap2/graphenv:
SEG=:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vitpose_hacc
B=/home/florian/.cache/ff_r5_tmp/vp_before5
mkdir -p /home/florian/.cache/ff_r5_tmp/vp_before5
git archive HEAD src | tar -x -C /home/florian/.cache/ff_r5_tmp/vp_before5
H="## $(git rev-parse --short=9 HEAD) + uncommitted vitpose (q5) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/golden.log
gold() {  # label, src, segon, patch
  echo "vitpose $1 SEGON=$3 FF_VP_PATCH=$4" >> $W/golden.log
  FF_VP_PATCH=$4 SEGON=$3 PYTHONPATH=$G$2$SEG $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and vitpose and kernels" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "^ERRORS|^PARITY|FAILED|AssertionError|passed|failed" | sort -u >> $W/golden.log
}
gold new $PWD/src "" c4
gold new $PWD/src flash_hacc,cudnn_hacc c4
echo "$H" >> $W/ab.log
for r in vitpose-base vitpose-plus-small vitpose-base-simple vitpose-plus-huge; do
  LABEL=before PYTHONPATH=$G$B/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -1 >> $W/ab.log
  LABEL=mid PYTHONPATH=$G$PWD/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -1 >> $W/ab.log
  LABEL=after EXTRA=flash_hacc,cudnn_hacc PYTHONPATH=$G$PWD/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -1 >> $W/ab.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qvh5 /home/florian/.cache/ff_r5_tmp/vitpose_hacc_ab /home/florian/.cache/ff_r5_tmp/vp_before5
echo done >> $W/golden.log
