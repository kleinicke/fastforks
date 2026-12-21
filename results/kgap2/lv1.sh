PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
for r in lvface-t lvface-b; do timeout 200 $PY results/kgap2/lvface_alts.py $r --out results/kgap2/lvface_alts.jsonl; done
