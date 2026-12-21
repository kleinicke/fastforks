# Pre-folded float16 copies (BatchNorm folded at conversion), 2026-12-09

Branch `dev/v0.4.2-fold`, pushed to `origin/dev/v0.4.2` at d4b0d574c (tool code: 6997491c0, 07f9870c2, 94c174fe2); per-fold choice, migrations
and q5-q7: 891503ab5 and later; memfof / sea-raft / las2 / timm `fuse` through the core and q9-q12: 8df54a894.
RTX 5060 Ti 16 GB, torch 2.14.1+cu130. Nothing uploaded to Hugging Face.

## What

`tools/fp16_autokeep.py OUT REF --fold` records every `shared/bn_fold.fold_conv_bn` call in portable and kernels mode,
matches the folds to file keys (value hash), keeps the folds both modes make, writes a float32 file with `w'`, `b'`
and without the BatchNorm tensors (metadata `fastforks_folded_bn`, `fastforks_folded_from`), checks that every served
tensor is bit-identical to the unfolded file (dropping folds near a differing path, up to 4 rounds), then runs the
normal autokeep (float16 except bit-changing prefixes) on it. The reader puts back BatchNorm stand-ins (gamma 1, var 1,
mean -0.0) that `bn_fold.stand_in` turns into a no-op fold; old files (no metadata) load as before.

Commands (capped units, `/home/florian/.cache/ff_r5_tmp/fold/unit.sh`, loads under gpulock-low; queue scripts q2-q8.sh
there):

    python tools/fp16_autokeep.py OUT REF ... --fold --json OUT/autokeep.jsonl        # safetensors refs
    python results/fp16_batch3/prepare.py OUT REF --json OUT/prepare.jsonl           # pickle refs: flat copy, then
    python tools/fp16_autokeep.py OUT REF --src OUT/REF-flat.safetensors --fold ...
    FASTFORKS_GOLDEN_PATH=golden python results/fp16_fold/verify.py OUT REF          # under gpulock-low
    python results/fp16_fold/bench.py OUT REF                                        # under gpulock

Files: `autokeep.jsonl` (all fold runs, incl. refs with nothing to fold), `manifest.jsonl` (per ref: action, sha256,
bytes, source sha, hosted bytes, unfolded bytes, choice, keep list, HDD path), `verify.jsonl`, `bench.jsonl`;
`choose.py` (smallest verified file per ref over the runs), `publish.py` (stage / upload / wire). The proposed files are on
`/mnt/hdd/projects/experiments/017-fastforks-lib/results/fp16_fold_2026-12-09/` (2.2 GB, 30 files).

## Bytes (float16 file; all identical = True, 0 differing served tensors in both modes)

Each ref's file is the smallest bit-identical copy of all `--fold` runs (q2-q7, `choose.py`): `fp16_autokeep --fold`
makes the folded and the unfolded copy with the same comparison filter and keeps the smaller (`choice`); the 90 s shrink
budget of autokeep makes keep lists and sizes vary between runs (efficientvit-sam-l1 folded: 140.3 MB in q3, 184.3 MB in
q5), so `choose.py` keeps the smallest verified file per ref. MB = 10^6 bytes.

| ref | fp32 | hosted fp16 | unfolded fp16 | proposed fp16 | choice | vs fp32 | action |
|---|---|---|---|---|---|---|---|
| hgnetv2_b2 | 45.0 | 34.7 | 34.7 | 22.5 | folded | -50.1 % | replace |
| hgnetv2_b3 | 65.4 | 52.9 | 52.9 | 32.6 | folded | -50.1 % | replace |
| hgnetv2_b4 | 79.4 | 66.9 | 66.9 | 39.6 | folded | -50.1 % | replace |
| hgnetv2_b5 | 158.7 | - | 146.3 | 79.2 | folded | -50.1 % | new |
| hgnetv2_b6 | 301.8 | - | 289.3 | 150.6 | folded | -50.1 % | new |
| dfine-s-coco | 41.5 | 31.1 | 32.4 | 24.1 | folded | -41.8 % | replace |
| dfine-m-coco | 78.7 | 65.6 | 68.9 | 51.3 | folded | -34.8 % | replace |
| dfine-l-coco | 125.6 | - | 111.9 | 90.0 | folded | -28.4 % | new |
| dfine-x-coco | 251.6 | - | 248.0 | 182.9 | folded | -27.3 % | new |
| efficientvit_b2.r288 | 97.5 | 64.7 | 73.5 | 48.8 | folded | -50.0 % | replace |
| efficientformer_l1 | 49.3 | - | 42.0 | 33.5 | folded | -32.2 % | new |
| efficientformer_l3 | 126.0 | - | 96.7 | 88.1 | folded | -30.1 % | new |
| efficientformer_l7 | 329.5 | 250.9 | 261.9 | 240.0 | folded | -27.2 % | replace |
| efficientvit-sam-l0 | 139.4 | 117.3 | 117.3 | 95.9 | folded | -31.2 % | replace |
| efficientvit-sam-l1 | 190.9 | 160.9 | 159.3 | 140.3 | folded | -26.5 % | replace |
| efficientvit-sam-l2 | 245.7 | - | 233.0 | 198.1 | folded | -19.4 % | new |
| efficientvit-sam-xl0 | 468.2 | - | 398.9 | 335.7 | folded | -28.3 % | new |
| efficientvit-sam-xl1 | 814.0 | - | 738.4 | 737.8 | folded | -9.4 % | skip (< 15 %) |
| efficientformerv2_l / s2 | 106.2 / 51.4 | - | 104.7 / 50.3 | 100.5 / 48.5 | folded | -5 % | skip (< 15 %) |
| repvit m0_9 300e / 450e | 22.2 | - | 21.8 | 17.4 / 17.1 | folded | -22 / -23 % | new |
| repvit m1_0 300e / 450e | 29.5 | - | 29.0 | 22.7 / 23.5 | folded | -23 / -21 % | new |
| repvit m1_1 300e / 450e | 35.5 | - | 34.9 | 27.2 / 27.2 | folded | -23 / -24 % | new |
| repvit m1_5 300e / 450e | 59.1 | - | 57.8 / 58.0 | 46.8 / 46.6 | folded | -21 / -21 % | new |
| repvit m2_3 300e | 95.5 | - | 93.3 | 80.7 | folded | -15.5 % | new |
| repvit m2_3 450e | 95.5 | - | 93.5 | 81.8 | folded | -14.4 % | skip (< 15 %) |
| shvit_s1 / s2 | 25.5 / 46.2 | - | 25.5 / 46.2 | 14.0 / 24.4 | folded | -45 / -47 % | new |
| shvit_s3 / s4 | 57.3 / 66.8 | - | 55.3 / 65.0 | 32.7 / 39.1 | folded | -43 / -41 % | new |
| las2 s / m / l / h | 24.4 / 41.9 / 109.3 / 46.7 | - | 24.3 / 41.8 / 109.1 / 46.5 | 24.2 / 41.5 / 108.2 / 46.3 | folded | -1 % | skip (< 15 %) |
| memfof | 303.2 | - | 303.2 | 303.0 | folded | -0.04 % | skip (< 15 %) |

Hosted copies: 9 files 845 MB -> 695 MB (-18 %); 8 new repos 1158 MB. The folded copy won for every ref in these runs;
the unfolded one is kept automatically where it is smaller (xl1 in q3: unfolded 725.8 < folded 762.9 MB; still < 15 %).
repvit / shvit / las2 / memfof (q11, `~/.cache/ff_r5_tmp/fold/q11.sh`) fold now that their folds go through the core
in both modes (code below); 13 new files pass the bar (repvit x9, shvit x4: 420 MB). las2 stays at ~1 % (its float16 file
keeps most tensors float32 to stay bit-identical); memfof 0.04 % and sea-raft-m 0.23 % (q8) run under autocast, so
their float16 file only drops the BatchNorm tensors;
memfof-kitti / sintel / spring and the other sea-raft refs were not run. Nothing to fold (no `bn_fold` call):
coatnet_rmlp_2 (kernels-only pre-activation BN), video-depth-anything-s, moge-2-vits-normal.

## Accuracy, speed, memory

q12 (code 8df54a894): GPU goldens of memfof / sea-raft / las2 / repvit / shvit / coatnet 102 / 102 pass, core tests 176
pass; verify.py of the 13 new files 26 / 26 PASS, max |diff| 0 vs the original in both modes. Speed and memory of the
code change (the runtime fold through the core; `speed_both_modes.jsonl`, first call + 3 warm-up, median of 3 x 5;
old / new / repeat): las2-l kernels 375x1242 22.35 / 22.61 / 22.36 ms, sea-raft-m portable 1080p 269.4 / 251.3 /
251.1 ms (kernels 67.0 / 66.3 / 66.2), memfof portable 1080p 365.4 / 360.7 / 360.9 ms (kernels 216.8 / 216.7 / 216.9),
repvit_m2_3 and shvit_s4 within +-2 %; peak alloc unchanged (+-1 MB), reserved -12 MB (repvit) to +18 MB (memfof
portable 1080p).

coatnet_rmlp_2 kernels "+83 MB over portable" (floor): not the fold. `_optimize/blocks.cache_relpos_bias` (fa230dd06,
12.8 -> 10.0 ms) caches the 16 relative-position bias tables (138.6 MB float16, the weights are 140.9 MB) in both modes;
the floor's portable row (2026-11-11, 296 / 330 MB) predates the cache, its kernels row (2026-12-07, 392 / 758 MB)
includes it. Now (384 px, `coatnet_rmlp_2_384_speed.jsonl`): portable 10.31 ms 435 / 490 MB, kernels 6.71 ms
406 / 462 MB, so kernels is 29 MB below portable. Portable floor rows re-measured 2026-12-09 (same protocol,
`results/kgap_trt/remeasure3/run.sh`, code 8829c6a6f, `coatnet_floor_2026-12-09.jsonl`, replaced in
`docs/data/speed.jsonl`): 384 13.93 -> 11.97 ms, 296 / 330 -> 454 / 508 MB; 224 sw_in1k 15.15 -> 10.59 ms and
224 sw_in12k_ft_in1k 12.76 -> 10.50 ms, both 207 / 240 -> 239 / 260 MB (alloc / reserved).

verify.py, 17 proposed refs x portable + kernels (the 6 files replaced by q5-q7 and xl1 re-verified; rows carry the file sha256): 34 / 34 golden PASS, output of the folded fp16 file vs the pinned
original: max |diff| 0 everywhere (the served tensors are bit-identical by construction, the check confirms it).

bench.py (float16, card floor input, 2 alternating reps per file, min of medians; old = card float16 copy, or the
float32 file cast on load where none is hosted): same speed and peak memory within noise, as expected for identical
tensors.

| ref | mode | ms old / folded | peak alloc MB | load s (rep 2) |
|---|---|---|---|---|
| hgnetv2_b4 | portable | 4.51 / 4.55 | 83 / 83 | 0.31 / 0.32 |
| hgnetv2_b4 | kernels | 2.44 / 2.41 | 76 / 76 | 0.35 / 0.35 |
| efficientvit_b2 | portable | 11.31 / 11.26 | 86 / 86 | 0.41 / 0.40 |
| efficientvit_b2 | kernels | 2.76 / 2.76 | 88 / 88 | 0.45 / 0.44 |
| dfine-s | portable | 11.37 / 11.39 | 108 / 108 | 0.07 / 0.06 |
| dfine-s | kernels | 8.57 / 8.57 | 105 / 105 | 0.07 / 0.07 |
| efficientformer_l7 | portable | 8.56 / 8.60 | 311 / 311 | 0.71 / 0.71 |
| efficientformer_l7 | kernels | 6.88 / 6.86 | 309 / 309 | 0.78 / 0.77 |
| efficientvit-sam-l0 | portable | 11.23 / 11.21 | 162 / 162 | 0.20 / 0.18 |
| efficientvit-sam-l0 | kernels | 7.10 / 7.06 | 167 / 167 | 0.23 / 0.21 |
| dfine-x | portable | 18.66 / 18.62 | 232 / 232 | 0.27 / 0.24 |
| dfine-x | kernels | 13.58 / 13.54 | 227 / 227 | 0.27 / 0.25 |

First call: same (0.003-0.021 s after warm-up in the process). Load from a warm page cache; the smaller file mainly
saves download and disk.

bench.py ran on the q3/q4 files; the q5-q7 files serve the same tensors (bit-identical), so speed and memory are the
same.

## What is stored = what is served (`FastModel.original`)

The fold comparison leaves out tensors only `FastModel.original` holds (`._orig[0]`). That module is the user's module,
folded / cast in place by the runner (`FastModel.original` docs; `patch`: "modified in place ... keep a copy if you need
the original"); fastforks never runs it. The fp16 copy is served only for CUDA float16 (float32 loads the float32 file),
and the parity / fp32-original path (`tools/_original.load`) builds its own upstream module from the pinned float32
file. With a folded file, `original`'s unfused BatchNorms hold the stand-ins (gamma 1, var 1, mean -0.0, beta 0), so its
output differs from the unfolded one by at most eps / 2 per BatchNorm; every tensor the served model computes with is
bit-identical (checked per mode).

efficientformer_l7 attribution (q5, same filter in both copies): folded 240.0 MB, unfolded 261.9 MB, so the gain is the
fold (22 MB), not the filter. The filter alone does not shrink a file; without it the fold check kept 390 differing
tensors (the `original` copies) and dropped most folds. The hosted 250.9 MB vs 261.9 MB is the shrink budget's noise.

## Fold code coverage (tools/fold_core/survey.md G)

Migrated to the shared core, bit-identical (tests/test_bn_fold_core.py): cfnet, dat, dedode, loma, romav1/v2, omni_dc
(`fuse_conv_bn_eval` -> `bn_fold.fuse_conv_bn`), mmseg, zipdepth (`fuse_conv_bn_weights` -> `fuse_conv_bn`), and the
FastLiteMLA proj fold in `_optimize/blocks.py` (through `fold_conv_bn`: a stand-in is now a no-op there and the fold is
recorded for `--fold`). Left as they are: dfine / detr (already the core via `detection/_fold`), rt_monster_plusplus
(`cnn_kernels.bn_affine`), gemx / sam3dbody / depthsplat (no BatchNorm fold), numpy / MLX (Mac port, no MLX here), the
s/t-epilogue engines (raft_stereo / sea_raft / raft_engine / dinov2_linear / segformer), coatnet (kernels-only
pre-activation BN) and las2 (portable folds, kernels keeps an epilogue): equal numerics in both modes would change
shared kernels, not bit-identical.

## Further candidates (> 15 % bar)

The ranked list of the first pass (memfof x4, coatnet_rmlp_2, sea-raft, las2, repvit, shvit) is done: repvit and shvit
pass, memfof / sea-raft (autocast) and las2 stay ~0-1 %, coatnet has no fold in portable mode. Left, by fp32 bytes:
vitmatte-s/b (103 / 387 MB), alltracker (66 MB, MIT), locotrack-b (46 MB); sam2.1 (156-898 MB) and edgetam are limited
by non-BatchNorm keeps; efficientformerv2 reaches only ~5 %.

Re-survey (2026-12-09, `fp16_autokeep.py --fold`, both modes): vitmatte-s/b, alltracker, locotrack-b record 0 folds
(vitmatte's decoder BN is a cuDNN fp32 epilogue in kernels mode; alltracker / locotrack have no BatchNorm); autokeep
savings stay vitmatte-s 4 %, alltracker / locotrack-b 0.1 %: nothing added to the upload package.

Autocast probe (`autocast_probe.py list|convert` + `verify.py`): store only the conv / linear `.weight` keys of the
runner in fp16 (autocast rounds them to fp16 before the op anyway), everything else fp32. This is output identity on
the golden input, not the held-tensor identity of autokeep (the runner holds fp32 params). Max |copy - original|:

| ref | bytes saved | portable | kernels |
|---|---|---|---|
| vitmatte-s | 50 % | 0 | 0 |
| alltracker | 50 % | 0 | 0.0071 |
| locotrack-b | 50 % | 0 | 0.0077 |
| memfof | 50 % | 0.0042 | 0.0075 (golden FAIL) |
| sea-raft-m | 50 % | 0.048 | 0.042 |
| las2-l | 49 % | 0.18 | 0.25 |
| edgetam | 15 % | 0.025 | 0.019 |
| sam2.1-hiera-tiny / large | 5 % / 1 % | within golden | within golden |

Only vitmatte-s is output-identical in both modes (103.3 -> 52.1 MB, -50 %); it is not held-tensor identical.
Policy question for the user (not in the upload package): may a copy that is output-identical on the golden input in
every mode, but not held-tensor identical (the runner holds fp16-rounded conv / linear weights where it held fp32),
be served as `FileSpec.fp16`? If yes, vitmatte-s is the one candidate (`autocast_probe.py convert`).

## Upload package (prepared, not uploaded)

Branch `dev/v0.4.2-fold-upload` (off `dev/v0.4.2-fold`): `results/fp16_fold/wire.patch` = the card `fp16 = {...}` and
`tools/fp16_repos.toml` edits of `publish.py patch` (revision `REVISION`). Staged repos (README with the fold step,
LICENSE, NOTICE, config.json, conversion scripts, the file):
`/mnt/hdd/projects/experiments/017-fastforks-lib/results/fp16_fold_upload_2026-12-09/<repo>/`; licence notes:
`licence_notes.tsv` here. After approval: `python results/fp16_fold/publish.py upload <HDD dir> <stage dir> REF...`
(token from `~/.config/fastforks/hf.env`, one commit per repo, re-download + sha256 check, upload.jsonl), then
`publish.py wire REF...` (the real revisions, replaces the patch) and the targeted tests of results/fp16_batch3.
The 30 files (17 of the first pass, 13 repvit / shvit) and their sha256 are the `replace` / `new fp16 repo` rows of
`manifest.jsonl`. Licence: the upstream LICENSE file of the HF repo, else of the GitHub repos of the card (source,
evidence, `[[upstream.official]]`; a file GitHub reports as NOASSERTION is taken when its first line names the
licence: SHViT appends third-party notices); repvit m0_9-m1_1 and shvit_s1 are below the licence survey's size cut,
their audit rows are in `licence_audit_extra.tsv` (timm card metadata per variant, as for the larger ones).
