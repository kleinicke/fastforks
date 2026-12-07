# fp16 weight copies: bit-identity (2026-12-07)

Command: `python tools/fp16_identity.py REF FP16_FILE` (loads REF on CUDA from the float32 card file and from the fp16
file, compares every tensor the built runner holds bit for bit, per mode). GPU: RTX 5060 Ti 16 GB, torch 2.14.1+cu130,
base commit 067d34acd (+ the uncommitted wiring of this commit). Rows: `identity_2026-12-07.jsonl` (the last `ben2` rows
are the re-converted file with `--keep upsample1. upsample2.`; the earlier `ben2` kernels row is the failing first file).

| model | portable | kernels | wired |
|---|---|---|---|
| birefnet-lite | identical | identical | yes |
| megaloc | identical | identical | yes |
| ben2 (`--keep upsample1. upsample2.`, new revision) | identical | identical | yes |
| dfine-{s,m,l,x}-coco | 99-222 tensors differ (conv+BN folded in fp32) | same | no |
| sea-raft-m{,-kitti,-spring,-things} | 78 differ (`cnet.` etc.) | 7 differ (engine weights) | no |
| memfof{,-kitti,-sintel,-spring} | 20 differ | identical | no (identity needs ~all prefixes kept: no saving) |

Goldens (`tests/test_golden.py -k "birefnet-lite or ben2 or megaloc"`, gpulock-low): all `test_gpu` PASSED; `test_kernels_validated[ben2@1]`
fails on an unrelated kernel-hash record (`vit_gemm@e24d9aff88e4 not validated`), not on weights.
Bit-identity through the loader: `tests/test_fp16_identity.py` (GPU, slow) PASSED for the three wired models in both modes.
