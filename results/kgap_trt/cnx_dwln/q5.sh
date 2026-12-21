#!/bin/bash
# LOG 209 fuzz test (all widths) + A/B: ConvNeXt dwconv + LayerNorm fused (EXTRA=dw_conv) vs the same src without dw_conv. One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq5; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/cnx_dwln
FASTFORKS_FUZZ_SEEDS=40 PYTHONPATH=$PWD/src $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k dw7_layer_norm -m gpu -p no:cacheprovider -v > $W/fuzz.log 2>&1
echo "## $(git rev-parse --short=9 HEAD) + uncommitted dw7_ln 192-thread single variant + rows heuristic + V1 trunk wired + cooperative L1 line prefetch $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for a in "wd-convnext-tagger-v3 448 448" "convnext_tiny.fb_in22k_ft_in1k 224 224" "convnext_base.fb_in22k_ft_in1k 224 224" "convnext_base.fb_in22k_ft_in1k_384 384 384" "convnext_large.fb_in22k_ft_in1k 224 224" "convnextv2_base.fcmae_ft_in22k_in1k 224 224"; do
  set -- $a
  for lab in before after; do
    if [ $lab = before ]; then E=; else E=dw_conv; fi
    LABEL=$lab EXTRA=$E PYTHONPATH=$G:$PWD/src $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-900 >> $W/ab.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq5
echo done >> $W/ab.log
