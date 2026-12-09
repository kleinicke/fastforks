# Pre-folded float16 copies (BatchNorm folded at conversion), 2026-12-09

Branch `dev/v0.4.2-fold`, pushed to `origin/dev/v0.4.2` at d4b0d574c (tool code: 6997491c0, 07f9870c2, 94c174fe2).
RTX 5060 Ti 16 GB, torch 2.14.1+cu130. Nothing uploaded to Hugging Face.

## What

`tools/fp16_autokeep.py OUT REF --fold` records every `shared/bn_fold.fold_conv_bn` call in portable and kernels mode,
matches the folds to file keys (value hash), keeps the folds both modes make, writes a float32 file with `w'`, `b'`
and without the BatchNorm tensors (metadata `fastforks_folded_bn`, `fastforks_folded_from`), checks that every served
tensor is bit-identical to the unfolded file (dropping folds near a differing path, up to 4 rounds), then runs the
normal autokeep (float16 except bit-changing prefixes) on it. The reader puts back BatchNorm stand-ins (gamma 1, var 1,
mean -0.0) that `bn_fold.stand_in` turns into a no-op fold; old files (no metadata) load as before.

Commands (capped units, `/home/florian/.cache/ff_r5_tmp/fold/unit.sh`, loads under gpulock-low; queue scripts q2-q4.sh
there):

    python tools/fp16_autokeep.py OUT REF ... --fold --json OUT/autokeep.jsonl        # safetensors refs
    python results/fp16_batch3/prepare.py OUT REF --json OUT/prepare.jsonl           # pickle refs: flat copy, then
    python tools/fp16_autokeep.py OUT REF --src OUT/REF-flat.safetensors --fold ...
    FASTFORKS_GOLDEN_PATH=golden python results/fp16_fold/verify.py OUT REF          # under gpulock-low
    python results/fp16_fold/bench.py OUT REF                                        # under gpulock

Files: `autokeep.jsonl` (all fold runs, incl. refs with nothing to fold), `manifest.jsonl` (per ref: action, sha256,
bytes, source sha, hosted bytes, keep list, HDD path), `verify.jsonl`, `bench.jsonl`. The proposed files are on
`/mnt/hdd/projects/experiments/017-fastforks-lib/results/fp16_fold_2026-12-09/` (1.8 GB).

## Bytes (float16 file; all identical = True, 0 differing served tensors in both modes)

| ref | fp32 | hosted / unfolded fp16 | folded fp16 | vs fp32 | action |
|---|---|---|---|---|---|
| hgnetv2_b2 | 45.0 MB | 34.7 (hosted) | 22.5 | -50.1 % | replace |
| hgnetv2_b3 | 65.4 | 52.9 (hosted) | 32.6 | -50.1 % | replace |
| hgnetv2_b4 | 79.4 | 66.9 (hosted) | 39.6 | -50.1 % | replace |
| hgnetv2_b5 | 158.7 | 146.3 (not hosted, < 15 %) | 79.2 | -50.1 % | new |
| hgnetv2_b6 | 301.8 | 289.3 (not hosted) | 150.6 | -50.1 % | new |
| dfine-s-coco | 41.5 | 31.1 (hosted) | 24.3 | -41.5 % | replace |
| dfine-m-coco | 78.7 | 65.6 (hosted) | 55.0 | -30.1 % | replace |
| dfine-l-coco | 125.6 | 107.8 (not hosted) | 96.0 | -23.6 % | new |
| dfine-x-coco | 251.6 | 245.4 (not hosted) | 182.9 | -27.3 % | new |
| efficientvit_b2.r288 | 97.5 | 64.7 (hosted) | 48.8 | -50.0 % | replace |
| efficientformer_l1 | 49.3 | 44.3 (not hosted) | 33.5 | -32.2 % | new |
| efficientformer_l3 | 126.0 | 107.2 (not hosted) | 90.2 | -28.4 % | new |
| efficientformer_l7 | 329.5 | 250.9 (hosted) | 244.7 | -25.7 % | replace (small gain) |
| efficientvit-sam-l0 | 139.4 | 117.3 (hosted) | 95.9 | -31.2 % | replace |
| efficientvit-sam-l1 | 190.9 | 160.9 (hosted) | 140.3 | -26.5 % | replace |
| efficientvit-sam-l2 | 245.7 | 215.7 (not hosted) | 198.1 | -19.4 % | new |
| efficientvit-sam-xl0 | 468.2 | 398.9 (not hosted) | 367.1 | -21.6 % | new |
| efficientvit-sam-xl1 | 814.0 | 725.8 (not hosted) | 762.9 | -6.3 % | skip (folding is worse) |
| efficientformerv2_l / s2 | 106.2 / 51.4 | 104.7 / 50.3 | 100.5 / 48.5 | -5 % | skip (< 15 %) |

Hosted copies: 9 files 845 MB -> 704 MB (-17 %). 8 refs newly pass the 15 % bar of results/fp16_batch3.
Nothing to fold (no fold made in both modes): coatnet_rmlp_2 (kernels only), las2-l (portable only), repvit, shvit,
sea-raft-m, memfof, video-depth-anything-s, moge-2-vits-normal (no `bn_fold` call).

## Accuracy, speed, memory

verify.py, 17 proposed refs x portable + kernels: 34 / 34 golden PASS, output of the folded fp16 file vs the pinned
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

## Limits / open

- Only folds both modes make through `shared/bn_fold.fold_conv_bn` are pre-folded; kernels-only folds (e.g.
  `_optimize/blocks.py` LiteMLA, coatnet) and portable-only folds (las2) stay at runtime, families with their own
  arithmetic (dfine's own, detr, ...; results/fold_core/survey.md) fold at runtime as before.
- The fold comparison leaves out tensors only `FastModel.original` holds (`._orig[0]`, the user's module, not run);
  its unfused BatchNorms see the stand-ins (within eps / 2). Without this filter efficientformer_l7 kept 390 differing
  tensors; part of its gain may come from that filter.
- Folding can lose: if a conv's original float32 values are float16-exact but `w * s` is not and the conv must stay
  float32, the unfolded file is smaller (efficientvit-sam-xl1: 725.8 -> 762.9 MB). A per-fold choice (unfold folds
  whose conv lands in `keep`) would fix it; not done.
- Uploading: each repo's conversion script / README must describe the fold step (fp16_autokeep --fold), then the
  cards' `fp16 = {...}` and `tools/fp16_repos.toml` (revision, file sha) are updated as in results/fp16_batch3.
