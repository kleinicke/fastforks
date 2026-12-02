set -x
PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
P=results/kgap2/profile_kernels.py
O=results/kgap2/profile_before.jsonl
for m in kernels compile; do
  timeout 300 $PY $P retrieval lvface-t 480x640 $m --top 25 --out $O
  timeout 300 $PY $P depth zipdepth-base 994x1482 $m --top 25 --out $O
  timeout 300 $PY $P tracking locotrack-s 480x854 $m --top 30 --out $O
done
