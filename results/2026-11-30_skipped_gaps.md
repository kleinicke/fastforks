# Skipped-test gaps of the v0.3.1 GPU suite, closed (2026-11-30)

Commit under test: ae0a031e9 (dev/v0.3.1-clean), GPU NVIDIA GeForce RTX 5060 Ti, 2026-11-30, torch 2.14.1+cu130.

## Goldens (all pinned SHA-256 in golden.toml already; no pin changed)
- 273 refs had a pinned golden missing from `golden/` (the suite only selected refs whose file existed, so these ran as skips or never): copied the byte-identical (SHA-256 checked against golden.toml) files from `golden_ports/` into `golden/` (anycalib, anysplat, boq, depthsplat, distill-any-depth, flowformer, insid3, megaflow, megaloc, pi3, rf-detr keypoint/seg, romav1, tipsv2, track-on, video-depth-anything, hrnet, rtmw, rtmpose-*, tapnext-pp and more). `golden/` now has 626 files.
- loma-b64/b128/g/l/r: from `results/raw/2026-11-20_release_asset_upload/fresh-goldens/` (SHA-256 match).
- clip-{b32,b16,l14}-openai-text, siglip2-{b16,l16}-256-text: regenerated with tools/golden/image_text.py (transformers 5.19.0, weights from HF at the pinned revisions, CPU float32): all five reproduce the pinned SHA bit-identically.
- totalsegmentator-total-6mm: regenerated with tools/golden/totalsegmentator_ct.py (TotalSegmentator @ 88060518, nnunetv2 2.8.1, torch 2.15.0+cpu, ref-venvs/totalseg-v2, repos/TotalSegmentator): bit-identical to the pinned SHA.
- Not copied: grounding-dino-base (golden_ports file differs from the pin; not in the skipped list, left alone).

## FASTFORKS_WEIGHTS_PATH (written to /home/florian/.cache/ff_r5_tmp/wp)
`/home/florian/projects/data/ff-weights:/home/florian/.cache/fastforks:/home/florian/projects/data/gated_models:/home/florian/projects/data/gated_models/dinov3:/home/florian/.cache/fastforks/u2net`
(with `FASTFORKS_READ_CACHES=/home/florian/.cache/fastforks` the rtmdet / any2full / lingbot-map / sapiens / vggt / eomt / mapanything / omni-dc weights are found.)

## Runs (command: tests/test_golden.py -k "<refs>" -m gpu --slow, gpulock + systemd-run MemoryMax=16G, queue scripts in the session scratchpad run.sh / queue.sh)
All 43 previously skipped refs (37 reported + loma-g/l/r, clip-b32, tapnext) pass: 0 failures. Remaining skips are "has no kernels" (clip-*-openai-text, siglip2-*-text: portable only, as for all text towers).
Chunks: 8/8, 8/8, 8/8, 8/8, 10/10, 8/8, 5 passed + 3 no-kernels, 6 passed + 2 no-kernels, 8/8 (weights: any2full-s, eomt-l-dinov3-ade20k, lingbot-map, mapanything-apache), 8/8 (omni-dc, sapiens-seg-0.3b-goliath, vggt-1b, rtmpose-t-halpe26), rtmpose rest 12/12, 8/8, 4/4.
Note: 273 refs (see above) were never in the original GPU golden chunks because the chunk list came from `ls golden`; they have not been run by this task.

## Goldens never run in the 2026-11-30 suite (added after its chunk list)
241 refs with a golden (+ grounding-dino-base, whose `golden/` copy was replaced by the pinned 6054688b file; the `golden_ports/` copy was the stale pre-1117 one).
Command: `tests/test_golden.py -m gpu --slow -k <5 refs>` per chunk under gpulock, MemoryMax 16G (scratch `qb.sh`/`runb.sh`; the first queue stopped at chunk 24 on a full /tmp tmpfs, resumed from ref 116). Tested commit 5e950b5a1, RTX 5060 Ti, 2026-11-30.
Result: all 49 chunks passed (no failures), grounding-dino-base 4 passed.

## Follow-up: remaining never-run goldens (2026-11-30, commit 5e950b5a1, RTX 5060 Ti, torch 2.14.1+cu130)
- Refs with a golden in `golden/` that were in neither `runs/release_1130/gpu_full.log` nor the 13 chunks above: 241 (+ grounding-dino-base, below). Run as 5-ref chunks, `tests/test_golden.py -k "<refs>" -m gpu --slow`, each under one gpulock + `systemd-run -p MemoryMax=16G`, FASTFORKS_WEIGHTS_PATH from `ff_r5_tmp/wp`, FASTFORKS_READ_CACHES=/home/florian/.cache/fastforks.
- Result: all chunks rc=0, 0 failures, 0 unexpected skips (the log of the first 23 chunks was partly truncated by a disk-quota event; the chunk it cut was rerun, no failure seen).
- grounding-dino-base: golden.toml pins `grounding-dino-base@1-6054688b.npz` (sha 6054688b...), the corrected 2026-11-17 regeneration (`results/raw/2026-11-17_grounding_golden_repro/`). `golden_ports/` held the older pre-correction file (sha 1cc379c1..., = `runs/release_goldens_20261117/`). Placed the pinned file as `golden/grounding-dino-base@1.npz` (sha verified) and replaced the golden_ports copy (stale one kept as `.stale-pre-1117b`). No regeneration needed. GPU golden test passes (6 passed with yolox-x chunk).
