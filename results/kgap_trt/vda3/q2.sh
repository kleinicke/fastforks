#!/bin/bash
# frame_attn follow-up A/B (HEAD snapshot = base vs worktree = new, SEGON=frame_attn), output cmp, fuzz, goldens, CPU tests
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vda3q2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda3
git archive HEAD src | tar -x -C $TMPDIR
H="## $(git rev-parse --short=9 HEAD) + uncommitted frame_attn@$(grep build_id src/fastforks/kernels/frame_attn/manifest.toml | cut -d'"' -f2) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$H" >> $W/ab.log
for rep in 1 2; do
  for v in base new; do
    if [ $v = base ]; then S=$TMPDIR/src; else S=$PWD/src; fi
    for r in video-depth-anything-s video-depth-anything-metric-s; do
      [ $rep = 2 ] && [ $r = video-depth-anything-metric-s ] && continue
      echo "### $v rep $rep SEGON=frame_attn $r 32x994x1482" >> $W/ab.log
      SEGON=frame_attn PYTHONPATH=$PWD/results/kgap2/graphenv:$S $L .venv/bin/python results/kgap_trt/vda2/prof_vda_seg.py $r 32 994 1482 0 $TMPDIR/$v-$r.pt < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab.log
      [ $rep = 2 ] && continue
      echo "### $v SEGON=frame_attn $r 480x640 (one image)" >> $W/ab.log
      SEGON=frame_attn PYTHONPATH=$PWD/results/kgap2/graphenv:$S $L .venv/bin/python results/kgap_trt/gap8/prof_seg.py $r kernels 480 640 0 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/ab.log
    done
  done
done
for r in video-depth-anything-s video-depth-anything-metric-s; do
  .venv/bin/python results/kgap_trt/vda/cmp.py $TMPDIR/base-$r.pt $TMPDIR/new-$r.pt >> $W/ab.log 2>&1
done
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
echo "$H" >> $W/fuzz.log
FASTFORKS_FUZZ_SEEDS=9 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "frame_attn" -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | tail -14 >> $W/fuzz.log
echo "$H" >> $W/golden.log
SEGON=frame_attn $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and video" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "segon|bound|PASS|FAIL|passed|failed|Error|assert" | tail -16 >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py tests/test_depth_video_depth_anything.py "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q < /dev/null > $W/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vda3q2
