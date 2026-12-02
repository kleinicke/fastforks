# usage: auc_ab.sh <tag> <mode> <ref...>: pose AUC (MegaDepth-1500, every 5th pair) of the tree in $PWD; one GPU lock per chunk.
PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
L=/home/florian/projects/shared/bin/gpulock-low
K=/home/florian/projects/experiments/017-fastforks-lib/wt-xfeat-kspeed/results/xfeat_kspeed
R=/home/florian/projects/data/matching/megadepth1500
tag=$1; mode=$2; shift 2
W=$HOME/.cache/ff_r5_tmp/tmp_xfk/auc_$tag
for ref in "$@"; do
  for s in 0 500 1000; do
    $L timeout 170 $PY tools/eval_matching.py match --ref $ref --mode $mode --every 5 --start $s --stop $((s+500)) --work $W --root $R || echo "FAIL $ref $s"
  done
  $PY tools/eval_matching.py score --ref $ref --mode $mode --every 5 --work $W --root $R --commit "$COMMIT" --out $K/auc.jsonl
done
