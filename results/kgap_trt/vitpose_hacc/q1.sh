#!/bin/bash
# LOG 207: vitpose whole-call A/B (before = HEAD src, mid = patch GEMM, after = + flash_hacc,cudnn_hacc) and goldens. One capped unit; GPU steps via gpulock-low, < 3 min each.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qvh1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
G=$PWD/results/kgap2/graphenv:
SEG=:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vitpose_hacc
B=/home/florian/.cache/ff_r5_tmp/vp_before
mkdir -p /home/florian/.cache/ff_r5_tmp/vp_before
git archive HEAD src | tar -x -C /home/florian/.cache/ff_r5_tmp/vp_before
H="## $(git rev-parse --short=9 HEAD) + uncommitted vitpose $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/ab.log
for r in vitpose-base vitpose-plus-small vitpose-base-simple; do
  LABEL=before PYTHONPATH=$G$B/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -2 >> $W/ab.log
  LABEL=mid PYTHONPATH=$G$PWD/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -2 >> $W/ab.log
  LABEL=after EXTRA=flash_hacc,cudnn_hacc PYTHONPATH=$G$PWD/src $L .venv/bin/python $W/ab.py 1080 1920 $r < /dev/null 2>&1 | grep -v "Warn\|warn" | tail -2 >> $W/ab.log
done
echo "$H" >> $W/golden.log
for sg in "" flash_hacc,cudnn_hacc; do
  echo "vitpose SEGON=$sg" >> $W/golden.log
  SEGON=$sg PYTHONPATH=$G$PWD/src$SEG $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and vitpose and kernels" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "segon|bound|err|PASS|FAIL|passed|failed|Error" | tail -16 >> $W/golden.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qvh1 /home/florian/.cache/ff_r5_tmp/vitpose_hacc_ab /home/florian/.cache/ff_r5_tmp/vp_before
echo done >> $W/golden.log
