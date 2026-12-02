# Pose AUC on MegaDepth-1500 (every 5th pair = 300) for both XFeat refs, kernels mode; one GPU lock per chunk.
PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
L=/home/florian/projects/shared/bin/gpulock-low
W=$HOME/.cache/ff_r5_tmp/tmp_xfk/auc
R=/home/florian/projects/data/matching/megadepth1500
for ref in xfeat xfeat-lighterglue; do
  for s in 0 500 1000; do
    $L timeout 170 $PY tools/eval_matching.py match --ref $ref --mode kernels --every 5 --start $s --stop $((s+500)) --work $W --root $R || echo "FAIL $ref $s"
  done
  $PY tools/eval_matching.py score --ref $ref --mode kernels --every 5 --work $W --root $R --commit "$COMMIT" --out results/xfeat_kspeed/auc.jsonl
done
