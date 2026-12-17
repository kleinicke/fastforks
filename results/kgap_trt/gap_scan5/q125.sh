#!/bin/bash
# Kernel-time scans: gmflow scale2 (FUSED_MATCH on) + RAFT-extractor flow/stereo refs (BasicBlock add+ReLU candidates).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q125; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap_scan5
P=results/kgap_trt/gap_scan2/prof.py
$L .venv/bin/python $W/prof_gm.py gmflow-scale2-things < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
$L .venv/bin/python $W/prof_gm.py gmflow-scale2-regrefine6-things < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
for r in memflow gimm-vfi-r crestereo-eth3d dlnr-middlebury foundationstereo-vit-s defom-stereo-vitl-sceneflow igev-stereo-sceneflow; do
  $L .venv/bin/python $P $r < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
done
rm -rf $TMPDIR
