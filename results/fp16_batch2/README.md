# fp16 batch 2 (2026-12-07)

Survey "ok" models converted with autokeep (bit-identical runner tensors in portable and kernels mode), golden-checked,
uploaded as public fastforks/<ref>-fp16 repos and wired via card `fp16 = {...}` + tools/fp16_repos.toml.
Driver: driver.sh (95 refs), logs driver_*.log, data autokeep.jsonl verify.jsonl upload.jsonl skips.tsv.
Result: 48 wired in the last run (plus 2 D-FINE, tipsv2, vitpose, siglip earlier in this batch); skips (with reason) in skips.tsv:
no bit-identical file (16), no licence file with copyright notice (9), saving < 15% (19), autokeep over 3 min (1).
Not run: 8 files > 2 GB (3 min lock budget), non-safetensors weights.
