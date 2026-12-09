#!/bin/bash
# golden error rows of the SDPA bi-attention computed in fp32 (precision probe, not shipped)
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
M=src/fastforks/detection/models/grounding_dino/model.py
cp $M $TMPDIR/gd_new.py
trap "cp $TMPDIR/gd_new.py $M" EXIT
sed -i 's/    ov = F.scaled_dot_product_attention(qv, kt, vt, attn_mask=mt, scale=1.0)/    ov = F.scaled_dot_product_attention(qv.float(), kt.float(), vt.float(), attn_mask=mt, scale=1.0).to(vt.dtype)/; s/    ot = F.scaled_dot_product_attention(kt, qv, vv, attn_mask=mv, scale=1.0)/    ot = F.scaled_dot_product_attention(kt.float(), qv.float(), vv.float(), attn_mask=mv, scale=1.0).to(vv.dtype)/' $M
grep -c "float(), attn_mask" $M
/home/florian/projects/shared/bin/gpulock timeout 900 .venv/bin/python results/kopt_2026-12-09/gdino/errs.py sdpa_fp32 mm-grounding-dino-tiny@1 mm-grounding-dino-base@1 >> results/kopt_2026-12-09/gdino/errs.jsonl
