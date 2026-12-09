#!/bin/bash
# verify: OCR to_host, Grounding DINO SDPA fusion, SAM / tokenizer / raft engine / rtmo / cellpose dedup
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
G=/home/florian/projects/shared/bin/gpulock
echo "== cpu tests $(date +%T)"
.venv/bin/python -m pytest -v -p no:cacheprovider tests/test_image.py tests/test_instances_index.py tests/test_ocr_ppocrv5.py tests/test_ocr_ppocrv6.py tests/test_detection_grounding_dino.py tests/test_clip_tokenizer_edges.py tests/test_mobile_sam.py tests/test_sam_attention.py tests/test_sam3_net.py tests/test_sam3_preprocess.py tests/test_detection_cellpose_sam.py tests/test_pose_rtmo.py tests/test_flow_sea_raft.py 2>&1 | grep -E "PASS|FAIL|ERROR|passed|failed" | grep -v PASSED
echo "== goldens $(date +%T)"
$G timeout 2400 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "ppocr or grounding or llmdet or sam or cellpose or rtmo or sea-raft or raft-stereo" 2>&1 | grep -E "PASS|FAIL|ERROR|passed|failed" | grep -v PASSED
echo "== gdino A/B $(date +%T)"
M=src/fastforks/detection/models/grounding_dino/model.py
O=results/kopt_2026-12-09/gdino
cp $M $TMPDIR/gd_new.py
trap "cp $TMPDIR/gd_new.py $M" EXIT
REFS="grounding-dino-tiny grounding-dino-base mm-grounding-dino-tiny llmdet-large"
for r in 1 2; do
  cp $TMPDIR/gd_new.py $M
  .venv/bin/python tools/speed_check.py run --modes kernels portable --force --no-profile --prefix "$G timeout 600" --only $REFS --out $O/ab_new_r$r.jsonl
  git show HEAD:$M > $M
  .venv/bin/python tools/speed_check.py run --modes kernels portable --force --no-profile --prefix "$G timeout 600" --only $REFS --out $O/ab_old_r$r.jsonl
done
echo "== done $(date +%T)"
