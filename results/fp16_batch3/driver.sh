#!/bin/bash
# usage: driver.sh TODO_TSV   (ref<TAB>P|S<TAB>bytes)   per ref: [prepare (pickle)] -> autokeep -> verify -> stage -> upload -> wire; skips -> skips.tsv; commit + push every 10 refs
cd /home/florian/projects/experiments/017-fastforks-lib/wt-fp16c || exit 1
R=results/fp16_batch3; O=/home/florian/.cache/ff_r5_tmp/fp16c; S=/home/florian/.cache/ff_r5_tmp/fp16stage_c
PY=/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/bin/python
n=0; k=0
skip() { printf "%s\t%s\n" "$1" "$2" >> $R/skips.tsv; echo "SKIP $1: $2"; rm -rf "$O/$3"; }
while IFS=$'\t' read -r ref kind size; do
  n=$((n+1))
  grep -q "\"ref\": \"$ref\"" $R/upload.jsonl 2>/dev/null && continue
  awk -F"\t" -v r="$ref" '$1==r{f=1} END{exit !f}' $R/skips.tsv 2>/dev/null && continue
  df / --output=avail -B1G | tail -1 | awk '{exit !($1<14)}' && { echo "disk low, stop"; break; }
  rm -rf "$O/$n"; mkdir -p "$O/$n"
  cls=gpu; mem=14G; [ "$size" -gt 1000000000 ] && { cls=suite; mem=20G; }
  echo "== $ref ($n, $kind, $size)"
  src=()
  if [ "$kind" = P ]; then
    CLASS=$cls MEM=$mem $R/unit_cpu.sh fp16cpr$n 900 $R/prepare.py "$O/$n" "$ref" --json $R/prepare.jsonl >/dev/null 2>&1
    [ -f "$O/$n/$ref-flat.safetensors" ] || { skip "$ref" "$(grep "\"ref\": \"$ref\"" $R/prepare.jsonl | tail -1 | $PY -c 'import json,sys;print(json.loads(sys.stdin.read()).get("why","prepare failed"))' 2>/dev/null || echo 'prepare failed')" $n; continue; }
    src=(--src "$O/$n/$ref-flat.safetensors")
  fi
  CLASS=$cls MEM=$mem $R/unit_ak.sh fp16cak$n 2400 tools/fp16_autokeep.py "$O/$n" "$ref" "${src[@]}" --json $R/autokeep.jsonl >/dev/null 2>&1
  rm -f "$O/$n/$ref-flat.safetensors"
  [ "$($PY $R/decide.py "$ref")" = OK ] || { tail -1 $R/skips.tsv; rm -rf "$O/$n"; continue; }
  $R/unit.sh fp16cvf$n 1500 $R/verify.py "$O/$n" "$ref" 2>&1 | grep -E "PASS|FAIL|no golden" | cut -c1-200
  [ "$($PY $R/decide.py "$ref" post)" = OK ] || { tail -1 $R/skips.tsv; rm -rf "$O/$n"; continue; }
  st=$(HFENV=1 $R/unit_cpu.sh fp16cst$n 600 $R/publish.py stage "$O/$n" $S "$ref" 2>&1 | tail -1)
  case "$st" in staged*) ;; *) skip "$ref" "staging refused: $st" $n; continue;; esac
  HFENV=1 CLASS=gpu MEM=12G $R/unit_cpu.sh fp16cup$n 3000 $R/publish.py upload "$O/$n" $S "$ref" 2>&1 | grep -E "re-download|exists|Error|error" | tail -2
  if grep -q "\"ref\": \"$ref\"" $R/upload.jsonl && PYTHONPATH=src $PY $R/publish.py wire "$ref"; then k=$((k+1)); else printf "%s\tupload or wiring failed\n" "$ref" >> $R/skips.tsv; fi
  rm -rf "$O/$n" "$S/$ref-fp16"
  if [ $((k % 10)) = 0 ] && [ $k -gt 0 ] && [ "$last" != $k ]; then last=$k
    git add -A src tools; git add -f $R/*.jsonl $R/*.tsv $R/*.py $R/*.sh
    git commit -qm "Serve float16 copies (batch 3, pickle and >2 GB weights): $k wired so far" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
    git fetch -q origin; git rebase origin/dev/v0.4.1 2>&1 | tail -1; git push -q origin HEAD:dev/v0.4.1 2>&1 | tail -1
  fi
done < "$1"
git add -A src tools; git add -f $R/*.jsonl $R/*.tsv $R/*.py $R/*.sh
git commit -qm "Serve float16 copies (batch 3): $k wired in this run" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
git fetch -q origin; git rebase origin/dev/v0.4.1 2>&1 | tail -1; git push -q origin HEAD:dev/v0.4.1 2>&1 | tail -1
echo "DONE $n refs, $k wired"
