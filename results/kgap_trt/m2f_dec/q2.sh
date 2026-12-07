#!/bin/bash
# final: goldens (kernels oneformer, card default and mask_up on) + CPU rule tests, switch removed
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_m2fdec2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/m2f_dec
for s in "" mask_up; do
  echo "## final goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8 SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and (oneformer or mask2former)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
echo "## rules $(date '+%F %T')" > $W/rules.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_cards.py tests/test_torch_free.py tests/test_shape_caches.py tests/test_sdpa_mask.py "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q -rf >> $W/rules.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_m2fdec2
