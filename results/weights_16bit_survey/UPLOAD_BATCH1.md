# 16-bit weights upload, batch 1 (2026-12-07)

Owner approval: Hugging Face uploads to `fastforks` (2026-12-07), but only for very easy cases with a licence we are
really sure of. Inputs: `wt-v031-clean/results/weights_16bit_survey/{weights.tsv,licence_audit.tsv}` (survey of
2026-12-06). Evidence: re-fetched live on 2026-12-07. The raw responses are in
`~/.cache/ff_r5_tmp/tmp_hfw/cards/` (HF API json and README per repo; GitHub `/license` json and README per code repo).
Per-model rows: `UPLOAD_BATCH1.tsv`.

## Selection rules (all must hold)

1. `licence_audit.tsv` verdict `ok`, survey verdict `YES`, benefit `ok`/`high`, runtime float16 (not mixed/UNCLEAR).
2. The weights' own publisher states the licence (HF `cardData.license` of the repo the card pins), and that licence
   is Apache-2.0, MIT or BSD-3-Clause.
3. Nothing conflicts with that statement:
   - the code repo's licence (GitHub `/license`, checked live);
   - the README text;
   - the `base_model` chain;
   - a parent checkpoint;
   - a publisher note on training data.
4. The repo is ungated (`gated: false`), has no `extra_gated_fields`, and holds one safetensors file, which is
   already pinned in our card. The SHA-256 is re-checked before conversion.
5. Small to moderate sizes only (≤ 915 MB per file). No timm redistributions in this batch.

## Selected (15 models: 3498 MB of float32 → 1905 MB)

| refs | weights (pinned revision) | publisher licence (HF front matter, 2026-12-07) | code licence (GitHub, 2026-12-07) | notes |
|---|---|---|---|---|
| dfine-s/m/l/x-coco | ustc-community/dfine-{small,medium,large,xlarge}-coco @ f79e65b5 / 4ab9f5e4 / aa8f8211 / ea4f6be7 | `license: apache-2.0` | Peterande/D-FINE: Apache-2.0 | COCO-only checkpoints. Objects365 / obj2coco variants are **not** included (see dropped). |
| sea-raft-m, -m-kitti, -m-spring, -m-things | MemorySlices/Tartan-C-T{-TSKH,-TSKH-kitti,-TSKH-spring540x960}432x960-M @ 85a47dc9 / 695dd393 / eb97ef34 / 0ab5da9a | `license: bsd-3-clause` | princeton-vl/SEA-RAFT: BSD-3-Clause, © 2024 Princeton VL | MemorySlices is the authors' HF account, linked from the SEA-RAFT README. |
| memfof, -kitti, -sintel, -spring | egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH{,-kitti,-sintel,-spring} @ 6c6c9aa3 / c5df484e / 53575708 / bd8e677a | `license: bsd-3-clause` | msu-video-group/memfof: BSD-3-Clause, © 2024 Princeton VL, © 2025 MSU G&M Lab | `base_model` chain only through the authors' own `egorchistov/optical-flow-MEMFOF-*` repos, all bsd-3-clause. |
| birefnet-lite | ZhengPeng7/BiRefNet_lite @ aa62cd87 | `license: mit` | ZhengPeng7/BiRefNet: MIT, © 2024 ZhengPeng | Only the lite model. `birefnet` is already fp16; RMBG-2.0 is NC. |
| ben2 | PramaLLC/BEN2 @ e48a2076 (`model.safetensors` = BEN2_Base) | `license: mit` | PramaLLC/BEN2: MIT, © 2025 Prama LLC | The open base model only. |
| megaloc | gberton/MegaLoc @ a0f34722 | `license: mit` plus a LICENSE file in the repo | gmberton/MegaLoc: MIT, © 2024 Berton, Masone | DINOv2 backbone (Apache-2.0). |

Training data is recorded as a note only (project policy, 2026-10-31). The data notes for each model are in the
TSV. None of these publishers restricts the use of its weights because of the training data.

## Dropped from this batch

| candidate | why |
|---|---|
| vitpose-base, -base-simple, vitpose-plus | The HF card says apache-2.0, but the backbone starts from MAE weights (CC-BY-NC 4.0). The parent-weights licence conflicts. |
| tipsv2 | HF says apache-2.0. The GitHub README says "All other materials are licensed under CC-BY 4.0". The two statements conflict. |
| clipseg, owlv2 | The parent is OpenAI CLIP, which has no weights licence (owner decision in the audit). |
| grounding-dino-tiny/base | Trained on Objects365. The D-FINE README states that Objects365-trained checkpoints "may be subject to the Objects365 dataset terms and should not be assumed to be commercially cleared". Doubtful. |
| dfine obj2coco/obj365, deim, rtdetrv4 | Objects365 (as above), or the licence is only assumed from the code (`.pth`, no publisher statement). |
| vitmatte | Adobe Composition-1k training-data terms. Doubtful. |
| distill-any-depth | NC teachers. |
| depth-anything-v2 metric (hypersim / vkitti), metric video-depth-anything | Dataset terms. |
| prompt-depth-anything | ARKitScenes terms. |
| triposr | `extra_gated_fields`. |
| wd taggers, nsfw_vit, all timm rows | Deferred. Each timm row needs the base-weights licence checked; e.g. ConvNeXt is MIT on GitHub, while the timm card says apache-2.0. |
| `.pth` / non-safetensors originals, eomt, mm-grounding-dino, llmdet, da3, lwdetr | Deferred: batch 1 is single-file safetensors only. lwdetr: unclear re-host. Size. |
| everything NVIDIA, Apple, Sapiens2, NC, share-alike, openrail, custom, gated or "owner decision" | Out of scope by the owner's rule. |

## Conversion and verification

Conversion: `results/weights_16bit_survey/convert_batch1.py`, run in a capped unit (6 GB). It checks each original
against the SHA-256 and size that its card pins, then runs `tools/convert_fp16.py`. The log is `convert_batch1.jsonl`.

- Weight matrices and convolution kernels become float16.
- These stay float32:
  - BN running statistics;
  - position / token embeddings (the survey regex);
  - every 0-d / 1-d tensor (biases, norm affines, layer scales);
  - any matrix with |x| > 65504 or a relative fp16 round-trip error above 1e-3. No matrix in this batch hit this rule.
- MEMFOF also keeps its feature and context encoders (`fnet.`, `cnet.`, `--keep`) in float32. Its kernels path runs
  those encoders on float32 weights. In the first run (`*_try1.jsonl`) the files were float16 there, and `memfof@1`
  kernels missed the golden bound (flow mean error 0.00101 > 0.00099; the original gives 0.00085). Keeping only the
  depthwise kernels in float32 (`*_try2.jsonl`) did not help. With the two encoders kept in float32, the output in
  both modes equals the original's exactly. Cost: 189 MB instead of 152 MB per file (303 MB in float32).
- Integer tensors are copied unchanged. The conversion is deterministic: the D-FINE, SEA-RAFT, BiRefNet, BEN2 and
  MegaLoc files from try1 and the final run are byte-identical.

Verification: `verify_batch1.py` via `verify_unit.sh`. It runs in a capped unit (16 GB) under `gpulock-low`, on an
RTX 5060 Ti with torch 2.14.1+cu130, at commit f01f1d447. For each converted file:

- it runs `fastforks.<task>.load(ref, mode=..., device="cuda", weights=<converted file>)` on the stored golden input,
  for every mode the card has (portable, kernels);
- the result must pass the family's GPU golden tolerance (`golden.toml [tolerance]`, the bound that
  `tests/test_golden.py::test_gpu` asserts), with no kernel fallback;
- the original weights run alongside as a reference.

Result: all 30 checks (15 files × 2 modes) PASS; none dropped. Per-row numbers are in `VERIFY_BATCH1.tsv`; the raw
data is in `verify_batch1.jsonl`.

| family | fp16 vs original output |
|---|---|
| BiRefNet-lite, MegaLoc, MEMFOF | identical in both modes |
| BEN2 | identical in portable; kernels max \|Δα\| 0.002 |
| SEA-RAFT | identical in portable; kernels mean \|Δflow\| 0.0006 px |
| D-FINE | boxes move by 0.02-0.09 px on average (max 0.32 px). Against the golden, the fp16 error is 0.034-0.079 and the original's is 0.043-0.077 (bound 0.2 mean / 1.0 max). |

The uploads are recorded in `UPLOADED.tsv`.
