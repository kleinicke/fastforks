#!/bin/bash
# precision variants of the SDPA bi-attention: text side (ot) in fp32 / both in fp32; golden errors + speed (1 round each)
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
M=src/fastforks/detection/models/grounding_dino/model.py
O=results/kopt_2026-12-09/gdino
cp $M $TMPDIR/gd_new.py
trap "cp $TMPDIR/gd_new.py $M" EXIT
OT='s/    ot = F.scaled_dot_product_attention(kt, qv, vv, attn_mask=mv, scale=1.0)/    ot = F.scaled_dot_product_attention(kt.float(), qv.float(), vv.float(), attn_mask=mv, scale=1.0).to(vv.dtype)/'
OV='s/    ov = F.scaled_dot_product_attention(qv, kt, vt, attn_mask=mt, scale=1.0)/    ov = F.scaled_dot_product_attention(qv.float(), kt.float(), vt.float(), attn_mask=mt, scale=1.0).to(vt.dtype)/'
REFS="grounding-dino-tiny mm-grounding-dino-tiny llmdet-large"
for v in ot32 both32; do
  cp $TMPDIR/gd_new.py $M
  sed -i "$OT" $M; [ $v = both32 ] && sed -i "$OV" $M
  grep -c "float(), attn_mask" $M
  $G timeout 900 .venv/bin/python $O/errs.py $v mm-grounding-dino-tiny@1 mm-grounding-dino-base@1 grounding-dino-tiny@1 llmdet-tiny@1 >> $O/errs.jsonl
  .venv/bin/python tools/speed_check.py run --modes kernels portable --force --no-profile --prefix "$G timeout 600" --only $REFS --out $O/var_$v.jsonl
done
