# Pre-folded float16 copies (BatchNorm folded at conversion), 2026-12-09

Branch `dev/v0.4.2-fold`, pushed to `origin/dev/v0.4.2` at d4b0d574c (tool code: 6997491c0, 07f9870c2, 94c174fe2); per-fold choice, migrations
and q5-q7: 891503ab5 and later.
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
`/mnt/hdd/projects/experiments/017-fastforks-lib/results/fp16_fold_2026-12-09/` (1.8 GB).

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

Hosted copies: 9 files 845 MB -> 695 MB (-18 %); 8 new repos 1158 MB. The folded copy won for every ref in these runs;
the unfolded one is kept automatically where it is smaller (xl1 in q3: unfolded 725.8 < folded 762.9 MB; still < 15 %).
Nothing to fold (no fold made in both modes): coatnet_rmlp_2 (kernels only), las2-l (portable only), repvit, shvit,
sea-raft-m, memfof, video-depth-anything-s, moge-2-vits-normal (no `bn_fold` call).

## Accuracy, speed, memory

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

## Further candidates (> 15 % bar), ranked by possible saving

None of these folds in both modes today, so the saving is unknown until the tool runs (the fold gain ranged from 1 %
of fp32 for efficientformerv2 to 25 % for hgnetv2, where folded convs leave `keep`); each needs a code change first.
Ranked by fp32 bytes x refs (proxy for the download saved), then popularity:

| family (licence) | fp32 per ref | fp16 now | blocker |
|---|---|---|---|
| memfof x4 (BSD-3) | 303 MB | none | raft_engine s/t epilogue ignores stand-ins |
| coatnet_rmlp_2 x3 / coatnet_2 (Apache) | 296 MB | hosted (~20 %) | kernels-only pre-activation BN |
| sea-raft-m x4 / s x3 (BSD-3) | 79 / 36 MB | - | sea_raft engine s/t |
| las2 l / m / h (MIT) | 109 / 42 / 47 MB | - | portable / kernels fold mismatch |
| repvit m1_5 / m2_3 (Apache) | 59 / 95 MB | - | timm `fuse()`, no `bn_fold` call |
| shvit s2-s4 (MIT) | 46-67 MB | - | timm fuse, no `bn_fold` call |

Smaller: alltracker (66 MB, MIT), locotrack-b (46 MB), vitmatte-s/b (103 / 387 MB). sam2.1 (156-898 MB) and edgetam
are limited by non-BatchNorm keeps; efficientformerv2 reaches only ~5 %. The best next step by bytes x popularity is
the s/t engines (memfof, sea-raft); they would need to fold through the core (or honour the stand-ins) in both modes.

## Upload package (prepared, not uploaded)

Branch `dev/v0.4.2-fold-upload` (off `dev/v0.4.2-fold`): `results/fp16_fold/wire.patch` = the card `fp16 = {...}` and
`tools/fp16_repos.toml` edits of `publish.py patch` (revision `REVISION`). Staged repos (README with the fold step,
LICENSE, NOTICE, config.json, conversion scripts, the file):
`/mnt/hdd/projects/experiments/017-fastforks-lib/results/fp16_fold_upload_2026-12-09/<repo>/`; licence notes:
`licence_notes.tsv` here. After approval: `python results/fp16_fold/publish.py upload <HDD dir> <stage dir> REF...`
(token from `~/.config/fastforks/hf.env`, one commit per repo, re-download + sha256 check, upload.jsonl), then
`publish.py wire REF...` (the real revisions, replaces the patch) and the targeted tests of results/fp16_batch3.
The 17 files and their sha256 are the `replace` / `new fp16 repo` rows of `manifest.jsonl`.
