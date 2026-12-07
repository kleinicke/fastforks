#!/bin/bash
# usage: driver.sh REF...   per ref: autokeep -> verify -> stage -> upload -> wire; skips go to skips.tsv; every 10 refs a policy check, commit, push
cd /home/florian/projects/experiments/017-fastforks-lib/wt-fp16b || exit 1
R=results/fp16_batch2; O=/home/florian/.cache/ff_r5_tmp/fp16b2; S=/home/florian/.cache/ff_r5_tmp/fp16stage
PY=/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/bin/python
n=0; k=0
for ref in "$@"; do
  n=$((n+1)); df / --output=avail -B1G | tail -1 | awk '{exit !($1<12)}' && { echo "disk low, stop"; break; }
  rm -rf "$O/$n"; mkdir -p "$O/$n"
  echo "== $ref ($n)"
  $R/unit.sh fp16ak$n 175 tools/fp16_autokeep.py "$O/$n" "$ref" --json $R/autokeep.jsonl >/dev/null 2>&1
  [ "$($PY $R/decide.py "$ref")" = OK ] || { tail -1 $R/skips.tsv; rm -rf "$O/$n"; continue; }
  $R/unit.sh fp16vf$n 175 $R/verify.py "$O/$n" "$ref" 2>&1 | grep -E "PASS|FAIL|no golden" | cut -c1-200
  [ "$($PY $R/decide.py "$ref" post)" = OK ] || { tail -1 $R/skips.tsv; rm -rf "$O/$n"; continue; }
  st=$(HFENV=1 $R/unit_cpu.sh fp16st$n 280 $R/publish.py stage "$O/$n" $S "$ref" 2>&1 | tail -1)
  case "$st" in staged*) ;; *) printf "%s\tstaging refused: %s\n" "$ref" "$st" >> $R/skips.tsv; echo "$st"; rm -rf "$O/$n"; continue;; esac
  HFENV=1 $R/unit_cpu.sh fp16up$n 900 $R/publish.py upload "$O/$n" $S "$ref" 2>&1 | grep -E "re-download|exists|Error|error" | tail -2
  if grep -q "\"ref\": \"$ref\"" $R/upload.jsonl && PYTHONPATH=src $PY $R/publish.py wire "$ref"; then k=$((k+1)); else printf "%s\tupload or wiring failed\n" "$ref" >> $R/skips.tsv; fi
  rm -rf "$O/$n" "$S/$ref-fp16"
  if [ $((n % 10)) = 0 ]; then
    $R/unit_cpu.sh fp16pol 170 -m pytest tests/test_policy.py -k fp16 -q -p no:cacheprovider 2>&1 | tail -1
    git add -A src tools; git add -f $R/*.jsonl $R/*.tsv $R/*.py $R/*.sh
    git commit -qm "Serve float16 copies (batch 2, refs $((n-9))-$n of the list): $k wired so far, rest skipped (results/fp16_batch2/skips.tsv)" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
    git fetch -q origin; git rebase origin/dev/v0.4.1 2>&1 | tail -1; git push -q origin HEAD:dev/v0.4.1 2>&1 | tail -1
  fi
done
git add -A src tools; git add -f $R/*.jsonl $R/*.tsv $R/*.py $R/*.sh
git commit -qm "Serve float16 copies (batch 2, last refs): $k wired in this run" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
git fetch -q origin; git rebase origin/dev/v0.4.1 2>&1 | tail -1; git push -q origin HEAD:dev/v0.4.1 2>&1 | tail -1
echo "DONE $n refs, $k wired"
