#!/bin/bash
# sam3.1 COCO val2017 every-10th text-prompt mAP (tools/eval_coco.py, same protocol as the sam3 rows), 130 s locked chunks
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
cd $V; PY="/home/florian/.local/bin/uv run --no-sync --quiet --with pycocotools python"
for i in $(seq 30); do
  /home/florian/projects/shared/bin/gpulock timeout 400 $PY tools/eval_coco.py run --task promptable_segmentation --models sam3.1 --budget 130 --out results/kopt_2026-12-10/sam31/coco --tiers portable,kernels | tail -2 | cut -c1-300
  rc=${PIPESTATUS[0]}; echo "chunk $i rc=$rc"; [ "$rc" = 3 ] || break
done
$PY tools/eval_coco.py summarize --task promptable_segmentation --out results/kopt_2026-12-10/sam31/coco --rows results/kopt_2026-12-10/sam31/coco_rows.jsonl | tail -5
