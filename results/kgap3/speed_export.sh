#!/bin/bash
# usage: speed_export.sh OUT [modes]  -- same-protocol export rows (lib side) for the kgap3 models, workers under gpulock-low
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
OUT=$(realpath -m "$1")
$P tools/speed_check.py run --out "$OUT" --modes ${2:-portable kernels} --sides lib --force --timeout 1200 \
  --prefix "/home/florian/projects/shared/bin/gpulock-low" --only ${REFS:-teed uvdoc xfeat xfeat-lighterglue \
  locotrack-s locotrack-b lvface-t lvface-s lvface-b lvface-l zipdepth-base zipdepth-base-npu sapiens2-seg-0.4b \
  sapiens2-seg-1b sapiens2-normal-0.4b sapiens2-normal-1b sapiens2-pose-0.4b sapiens2-pose-1b}
