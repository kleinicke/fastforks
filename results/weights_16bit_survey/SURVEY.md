# 16-bit re-hosting survey of fastforks weights

- Commit: `b4b1bc1d6` (base of this worktree, `dev/v0.4.1` after merging origin/dev/v0.4.1); date 2026-12-06.
- Command: `ulimit -v 6000000; python3 -I results/weights_16bit_survey/survey.py && python3 -I results/weights_16bit_survey/build_report.py`
- Method: all `card.toml` weight entries (792 files, 223 models). Checkpoint headers only: safetensors JSON headers and a stub unpickler over the
  torch `data.pkl` (storage type and shape; tensor data never read, no torch import). Files not in `~/.cache/fastforks` (44, 27.8 GB) have no dtype:
  their after-size is assumed size/2. Sizes `after` count matrices and 1-D vectors at 2 bytes, BN stats and position embeddings/RoPE/cls tokens at 4.
- Files: `weights.tsv` (one row per weight file, 792), `models.tsv` (per model), `rows.json`/`models.json` (raw), `survey.py`, `build_report.py`.
- Read-only: nothing converted, nothing uploaded; licence texts were read by HTTPS GET only.

## Verdict rules

YES: Apache-2.0, MIT, BSD, CC-BY. YES-sa: CC-BY-SA (label, share-alike). YES-nc: NC licences (CC-BY-NC, S-Lab, NSCL, Apple research-only; label, non-commercial).
YES-openrail: OpenRAIL++ (label, use restrictions travel). YES-custom: NVIDIA Open Model License, Meta Sapiens2/VGGT (licence text allows redistribution of
derivatives with conditions). NO: gated on HF (DINOv3, SAM-licence, VGGT-Omega), MonSter(++) (redistribution restricted), GPL/AGPL code. UNCLEAR: owner decision.
Weights without their own licence inherit the code licence and are flagged `assumed` in `weights.tsv` (owner approval 2026-11-11; but `_core/files.py` says
assumed-licence weights are not hosted: see the owner decisions).

## Summary

| verdict | files | models (all files same verdict) |
|---|---|---|
| NO | 18 | 8 |
| UNCLEAR | 39 | 14 |
| YES-custom | 13 | 4 |
| YES-openrail | 6 | 3 |
| YES-nc | 56 | 19 |
| YES-sa | 4 | 2 |
| YES | 656 | 162 |
| mixed (variants differ) | - | 11 |

Benefit per file: high 153, n/a 153, unknown 44, ok 300, negligible 116, none 26 (high >= 200 MB saved, ok >= 20 MB, negligible < 20 MB, n/a = not a tensor file, none = already 16-bit or portable runs fp32).

Unique convertible files (benefit high or ok; the same upstream file used by several models counted once):

| verdict | files | before GB | after GB | saved GB |
|---|---|---|---|---|
| NO | 12 | 17.75 | 8.99 | 8.75 |
| UNCLEAR | 18 | 14.92 | 6.99 | 7.93 |
| YES-custom | 13 | 37.05 | 18.63 | 18.42 |
| YES-openrail | 5 | 8.96 | 4.59 | 4.37 |
| YES-nc | 39 | 53.21 | 27.58 | 25.63 |
| YES-sa | 1 | 2.70 | 1.41 | 1.29 |
| YES | 358 | 197.90 | 101.81 | 96.10 |

## (a) Recommended first batch

Rule: verdict YES, own (not assumed) licence evidence, cached and header-verified, portable runtime fp16/bf16, saving >= 200 MB per file.
87 unique files of 39 models: 146.93 GB -> 74.67 GB, download saving 72.25 GB. Largest 30 files:

| model | file | before MB | after MB | weights licence | plan |
|---|---|---|---|---|---|
| perception_encoder | vit_pe_core_gigantic_patch14_448.fb.safetensors | 7528 | 3770 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| perception_encoder | vit_pe_spatial_gigantic_patch14_448.fb.safetensors | 7408 | 3710 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| siglip2 | vit_giantopt_patch16_siglip_256.v2_webli.safetenso | 4653 | 2329 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| siglip2 | vit_giantopt_patch16_siglip_384.v2_webli.safetenso | 4655 | 2331 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| lingbot_map | lingbot-map.pt | 4632 | 2321 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| dinov2 | dinov2_vitg14_reg4_pretrain.pth | 4546 | 2279 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| dinov2 | dinov2_vitg14_pretrain.pth | 4546 | 2279 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| vjepa2 | vjepa2-vitg-fpc64-256/model.safetensors | 4138 | 2071 | Apache-2.0 | fp16; keep fp32: none |
| tapnext | tapnextpp_ckpt.pt | 2532 | 592 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| megaflow | megaflow-flow.safetensors | 3745 | 1878 | Apache-2.0 | fp16; keep fp32: bn_stats,pos_embed_etc |
| vitpose | vitpose-plus-huge-0ecb49f1.safetensors | 3598 | 1800 | Apache-2.0 | fp16; keep fp32: bn_stats,pos_embed_etc |
| lotus | unet-g/diffusion_pytorch_model.safetensors | 3470 | 1740 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| lotus | unet-d/diffusion_pytorch_model.safetensors | 3470 | 1740 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| marigold_normals | unet/diffusion_pytorch_model.safetensors | 3464 | 1737 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| sam_hq | sam_hq_vit_h.pth | 2571 | 1297 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| sam | sam_vit_h_4b8939.pth | 2565 | 1294 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| clip | vit_huge_patch14_clip_224.laion2b.safetensors | 2528 | 1266 | MIT | fp16; keep fp32: pos_embed_etc |
| image_text | siglip2-l16-256.model.safetensors | 3526 | 2289 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| tipsv2 | tipsv2-l14/model.safetensors | 1952 | 1045 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| vitpose | vitpose-plus-large-8b249f74.safetensors | 1738 | 870 | Apache-2.0 | fp16; keep fp32: bn_stats,pos_embed_etc |
| siglip2 | vit_so400m_patch16_siglip_256.v2_webli.safetensors | 1712 | 857 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| siglip2 | vit_so400m_patch16_siglip_512.v2_webli.safetensors | 1715 | 861 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| siglip2 | vit_so400m_patch14_siglip_224.v2_webli.safetensors | 1711 | 857 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| siglip2 | vit_so400m_patch14_siglip_378.v2_webli.safetensors | 1713 | 859 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| triposr | model.ckpt | 1677 | 840 | MIT | fp16; keep fp32: pos_embed_etc |
| owlv2 | owlv2-l14.safetensors | 1751 | 963 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |
| image_text | clip-l14-openai.model.safetensors | 1711 | 933 | MIT | fp16; keep fp32: pos_embed_etc |
| clip | vit_large_patch14_clip_224.openai.safetensors | 1711 | 933 | MIT | fp16; keep fp32: pos_embed_etc |
| moge | moge-3-vitl/model.pt | 1481 | 744 | MIT | fp16; keep fp32: pos_embed_etc |
| grounding_dino | mmgdino-large.model.safetensors | 1376 | 693 | Apache-2.0 | fp16; keep fp32: pos_embed_etc |

Models in the batch: siglip2 (9.33), perception_encoder (8.69), dinov2 (5.74), clip (4.11), grounding_dino (3.79), lotus (3.46), vitpose (2.92), image_text (2.87), vjepa2 (2.72), lingbot_map (2.31), marigold_normals (2.31), tapnext (1.94), sam_hq (1.89), sam (1.89), megaflow (1.87), moge (1.60), depth_anything_3 (1.33), lingbot_depth (1.28), wd_tagger (1.25), tipsv2 (1.25), convnext (1.19), owlv2 (1.04), triposr (0.84), convnext_features (0.68), efficientvit_sam (0.64), anycalib (0.64), cellpose_sam (0.62), yolox (0.61), dinov2_linear (0.61), megaloc (0.45), sam2 (0.45), waft_stereo (0.37), clipseg (0.25), lwdetr (0.24), nafnet (0.23), rtmdet (0.22), romav1 (0.22), drct (0.21), rfdetr (0.20) (saved GB).

Within the batch, upstream repos that already ship an fp16 variant are not listed separately: check the upstream repo for `*.fp16.safetensors` before converting (no point in re-hosting).

## (b) Owner decisions

1. UNCLEAR weights (model: files, reason):

   - c_foundationstereo: 1 file(s), LicenseRef-NVIDIA-Open-Model-Agreement: unrecognised licence LicenseRef-NVIDIA-Open-Model-Agreement
   - eomt: 2 file(s), MIT AND LicenseRef-DINOv3-License: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)
   - fastvit: 3 file(s), LicenseRef-Apple-Sample-Code: Apple sample-code licence covers 'Apple Software'; whether the weights fall under it is not stated
   - flexglue: 2 file(s), MIT AND LicenseRef-DINOv3-License AND BS: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)
   - gemx: 5 file(s), LicenseRef-NVIDIA-Open-Model-License AND: NVIDIA Open Model License: derivatives may be distributed with licence copy + attribution (custom, owner confirm); contains DINOv3-licensed (gated) co
   - insid3: 1 file(s), LicenseRef-DINOv3-License: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)
   - lineart: 2 file(s), LicenseRef-none: no weights licence stated (card: LicenseRef-none)
   - lineart_anime: 1 file(s), LicenseRef-none: no weights licence stated (card: LicenseRef-none)
   - lvface: 4 file(s), LicenseRef-noncommercial: HF metadata says MIT but README says the models are non-commercial research only (Glint360K)
   - metric3d: 1 file(s), LicenseRef-none: no weights licence stated (card: LicenseRef-none)
   - mvsanywhere: 1 file(s), assumed from code: inherited from code: 'non-commercial research use' stated without licence text (no redistribution clause readable); owner decision; CC-BY-NC-SA-4.0: n
   - nlf: 4 file(s), LicenseRef-noncommercial: 'non-commercial research use' stated without licence text (no redistribution clause readable); owner decision
   - pidinet: 1 file(s), assumed from code: inherited from code: research-only code licence; weights licence not separately stated
   - pointdit: 4 file(s), LicenseRef-DINOv3-License: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)
   - romav2: 1 file(s), MIT AND LicenseRef-DINOv3-License: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)
   - segformer: 2 file(s), LicenseRef-noncommercial: 'non-commercial research use' stated without licence text (no redistribution clause readable); owner decision
   - track_on: 4 file(s), MIT AND LicenseRef-DINOv3-License: contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)

2. Assumed-from-code weights: 62 convertible unique files, saving 7.53 GB, models: cas_gwcnet, cfnet, dfine, dlnr, flowseek, great_igev, gwcnet, igev_plusplus, igev_stereo, loma, midas, mocha_stereo, parseq, raft_stereo, rtdetrv2, selective_igev, unidepth_v2, unik3d, waft, zoedepth. Approved 2026-11-11 as licensed, but `src/fastforks/_core/files.py` says assumed-licence weights are not hosted: pick one.
3. YES-nc: 39 convertible files, saving 25.63 GB; models: anysplat, birefnet, bridgedepth, c_foundationstereo, clip, codeformer, cotracker, defom_stereo, depth_anything_3, depth_anything_v2, foundationstereo, gimm_vfi, matanyone, pi3, prompt_depth_anything, resplat, s2m2, segformer, unidepth_v2, unik3d, waft_stereo. Needs the label on the repo, README and card; yes/no to host at all.
3. YES-sa: 1 convertible files, saving 1.29 GB; models: nnfoundation. Needs the label on the repo, README and card; yes/no to host at all.
3. YES-openrail: 5 convertible files, saving 4.37 GB; models: depthfm, marigold. Needs the label on the repo, README and card; yes/no to host at all.
3. YES-custom: 13 convertible files, saving 18.42 GB; models: c_foundationstereo, c_radio, sapiens2, sapiens2_normal, sapiens2_pose. Needs the label on the repo, README and card; yes/no to host at all.
4. 39 YES-class files are not in the local cache (23.20 GB): dtype and saving unverified; a header GET (HTTP range) or a download is needed: approve downloading them.
5. Models whose portable mode runs float32 (3 models, 9 files, 0.19 GB): a 16-bit file halves the download but the runtime upcasts; only worth it if the loader upcasts exactly (no parity loss for fp16-representable values, but not bit-identical to the original fp32 file).
6. Re-hosting changes every card's weight entry (url, sha256, size) and drops the 'unchanged upstream weights are linked' rule of 2026-11-15; confirm that converted copies are the intended exception (the existing precedent is `-bf16`/`-nf4` repos).

## (c) Hard no (not re-hosted)

- dinov3 (4 files, 5.00 GB): DINOv3 weights are gated on HF; licence text allows derivatives only under the agreement (owner could override)
- dinov3_convnext (4 files, 1.44 GB): DINOv3 weights are gated on HF; licence text allows derivatives only under the agreement (owner could override)
- monster (2 files, 3.11 GB): MonSter(++) licence: redistribution only within academic/research contexts, commercial redistribution prohibited; CC-BY-NC-4.0: adapted material may be shared non-commerc
- monster_plusplus (1 files, 1.56 GB): MonSter(++) licence: redistribution only within academic/research contexts, commercial redistribution prohibited; CC-BY-NC-4.0: adapted material may be shared non-commerc
- rt_monster_plusplus (1 files, 0.17 GB): MonSter(++) licence: redistribution only within academic/research contexts, commercial redistribution prohibited
- sam3 (3 files, 3.44 GB): SAM License weights are gated on HF (cards: 'fastforks never mirrors them')
- sam3dbody (2 files, 2.81 GB): SAM License weights are gated on HF (cards: 'fastforks never mirrors them')
- vggt_omega (1 files, 4.58 GB): FAIR NC Research licence, gated on HF (VGGT-Omega): our rule = gated weights are never mirrored

## (d) Proposed procedure (plan only, nothing run)

1. Conversion script `tools/convert_weights_16bit.py <card-id> <file>` (outline; modelled on `tools/convert_seedvr2.py`): load header-first, then the state dict on CPU
   in a capped unit (`systemd-run --user --wait -p MemoryMax=8G`, TMPDIR on the SSD); cast F32 matrices and 1-D weights to the runtime dtype of the card (fp16, or bf16 for the bf16 cards);
   keep fp32: BN `running_mean/var/num_batches_tracked`, position embeddings, RoPE `freqs`, cls/reg tokens, logit scales and any tensor whose fp16 cast overflows (>65504) or underflows to zero
   (script aborts and lists it, as `tools/fp16_audit.py` does); keep non-float tensors unchanged; write safetensors with the same key names (torch pickles are re-saved as safetensors only
   if the loader handles it, else as `.pth` with the same structure); record the script, source sha256 and cast list in the repo README.
2. Parity: per model, run the family golden test (`tests/test_golden.py`, GPU) with the 16-bit file against the fp32-file golden and require the card's existing tolerance (no new tolerance);
   additionally `tools/fp16_stress.py` on the portable path; a model is published only if both pass; a failing tensor goes into the keep-fp32 list, not into a looser tolerance.
3. Naming/layout as the existing repos: `fastforks/<upstream-stem>-<dtype>` (`-fp16`, `-bf16`), one weights file at `resolve/main/<name>`, plus README.md, LICENSE (or the upstream licence file), NOTICE, the conversion script; staged by `tools/stage_hf.py weights` from a new entry in `tools/weights_repos.toml` (needs title, by, upstream rev, licence + evidence, files sha256, converted, precision, script, notice). No upload until the owner releases (`hf upload` is not part of this plan).
4. Card change: `[[variants.weights]]` url -> `https://huggingface.co/fastforks/<name>/resolve/main/<file>`, new sha256 and size; load code unchanged where it uses `load_state_dict` (it casts to the module dtype); families with a custom loader (ctypes, TorchScript, quantized) are checked by the golden test first.
5. Model-card text (README of each repo), attribution kept verbatim:
   - Permissive: "`<file>` is a modified version of `<upstream file>` from `<upstream repo>` (Copyright <holder>, <licence>), converted by the fastforks maintainers: tensors cast to <dtype> (list of fp32 tensors), saved as safetensors, no retraining. Licence: <SPDX>, text in LICENSE." Apache-2.0: NOTICE file with the same statement of changes (Section 4b); MIT/BSD: keep the copyright and licence text; CC-BY: credit, link, licence link, indicate changes.
   - YES-sa: same plus "This derivative is licensed under CC-BY-SA-<v>" (share-alike). YES-nc: "Non-commercial use only" at the top, original NC licence copied. YES-openrail: copy the use restrictions (Attachment A) and pass them on to users. YES-custom: copy the NVIDIA/Meta licence and include the required "Built with ..."/notice text.

## Per-model table

Columns: before -> after MB are the sums over the model's convertible files (benefit high/ok); `n` = weight files; commercial = weights+code allow commercial use (check = depends on licence conditions); loader = change needed in load code (`card` = only the weight entry url/sha256/size; `none` = no conversion).

| family | model | n | upstream dtype (bytes) | source | weights licence | code | comm. | verdict | proposed conversion | MB before -> after | benefit | risk | loader |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration | anycalib | 1 | F32 1281M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 1281 -> 644 | high | card: The fixed 480 x 640 FP16 TensorRT plan matched portable vertical field | card |
| calibration | geocalib | 1 | - | github.com | CC-BY-4.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | card: The standalone FP32 TensorRT benchmark accelerates the 416 x 320 field | none |
| classification | alexnet | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | coatnet | 10 | F32 1914M+I64 0M | hf:timm/coatnet_0_rw_224.sw_in, hf:timm/coatnet_1_rw_224.sw_in | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 1915 -> 962 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | convnext | 12 | F32 4268M | hf:timm/convnext_base.fb_in1k, hf:timm/convnext_base.fb_in22k | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 4268 -> 2137 | high | not cached: dtype unverified | card |
| classification | convnextv2 | 1 | - | hf:timm/convnextv2_base.fcmae_ | CC-BY-NC-4.0 | Apache-2.0 | no | YES-nc | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | davit | 3 | F32 664M | hf:timm/davit_base.msft_in1k, hf:timm/davit_small.msft_in1k | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 664 -> 333 | ok | - | card |
| classification | deit | 1 | - | hf:timm/deit_base_patch16_224. | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | densenet | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | dinov2_linear_cls | 2 | - | dl.fbaipublicfiles.com, hf:timm/vit_large_patch14_dino | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | document_figure | 1 | - | hf:docling-project/DocumentFig | MIT | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | efficientformer | 3 | F32 504M+I64 0M | hf:timm/efficientformer_l1.sna, hf:timm/efficientformer_l3.sna | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 505 -> 254 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | efficientformerv2 | 4 | F32 197M+I64 0M | hf:timm/efficientformerv2_l.sn, hf:timm/efficientformerv2_s0.s | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 158 -> 80 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | efficientnet | 2 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | efficientnetv2 | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | efficientvit | 1 | - | hf:timm/efficientvit_b2.r288_i | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified; card: Portable float16 at batch 1 is launch-bound: timm's linear attention c | none |
| classification | eva02 | 1 | - | hf:timm/eva02_large_patch14_44 | MIT | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | fastvit | 3 | F32 47M+I64 0M | hf:timm/fastvit_sa24.apple_dis, hf:timm/fastvit_t12.apple_dist | LicenseRef-Apple-Sample-Code | Apache-2.0 | check | UNCLEAR | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow); not cached: dtype unverified | none |
| classification | focalnet | 6 | F32 1337M | hf:timm/focalnet_base_lrf.ms_i, hf:timm/focalnet_base_srf.ms_i | MIT | Apache-2.0 | yes | YES | fp16; keep fp32: none | 1337 -> 670 | ok | - | card |
| classification | hgnetv2 | 7 | F32 699M+I64 0M | hf:timm/hgnetv2_b0.ssld_stage2, hf:timm/hgnetv2_b1.ssld_stage2 | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 650 -> 326 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | inception_v3 | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | mobilenetv1 | 1 | - | hf:timm/mobilenetv1_100.ra4_e3 | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | mobilenetv2 | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | mobilenetv3 | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | mobilenetv4 | 1 | - | hf:timm/mobilenetv4_conv_mediu | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | nsfw_vit | 1 | F32 343M | hf:Falconsai/nsfw_image_detect | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 343 -> 172 | ok | - | card |
| classification | pplcnet | 2 | - | hf:PaddlePaddle/PP-LCNet_x1_0_ | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| classification | regnet | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | repvit | 10 | F32 483M+I64 0M | hf:timm/repvit_m0_9.dist_300e_, hf:timm/repvit_m0_9.dist_450e_ | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 309 -> 157 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | resnet | 3 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | shufflenetv2 | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified; card: At 224 x 224 portable runs 5.0 ms / 39 MB (fp32 original 4.8 ms / 45 M | none |
| classification | shvit | 4 | F32 196M+I64 0M | hf:timm/shvit_s1.in1k, hf:timm/shvit_s2.in1k | MIT | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 170 -> 86 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | siglip | 1 | - | hf:timm/vit_so400m_patch14_sig | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | squeezenet | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | starnet | 4 | F32 79M+I64 0M | hf:timm/starnet_s1.in1k, hf:timm/starnet_s2.in1k | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| classification | swin | 1 | - | hf:timm/swin_base_patch4_windo | MIT | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | tinyvit | 5 | F32 321M+I64 0M | hf:timm/tiny_vit_11m_224.dist_, hf:timm/tiny_vit_21m_224.dist_ | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 299 -> 150 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| classification | vgg | 1 | - | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | vit | 1 | - | hf:timm/vit_base_patch16_224.a | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| classification | wd_tagger | 4 | F32 3294M | hf:SmilingWolf/wd-convnext-tag, hf:SmilingWolf/wd-eva02-large- | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none (+variants) | 3294 -> 1655 | high | card: Kernels allocate as much as portable (673 vs 669 MB) but reserve 806 v | card |
| depth | any2full | 3 | - | hf:zhiyuandaily/Any2Full | Apache-2.0/CC-BY-NC-4.0 | Apache-2.0 | no/yes | mixed YES-nc/YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| depth | depth_anything_3 | 5 | F32 16499M | hf:depth-anything/DA3-GIANT-1., hf:depth-anything/DA3-LARGE-1. | Apache-2.0/CC-BY-NC-4.0 | Apache-2.0 | no/yes | mixed YES-nc/YES | fp16; keep fp32: pos_embed_etc | 16500 -> 8277 | high | - | card |
| depth | depth_anything_v2 | 12 | F32 7321M | hf:depth-anything/Depth-Anythi, hf:xingyang1/Distill-Any-Depth | Apache-2.0/CC-BY-NC-4.0 | Apache-2.0 | no/yes | mixed YES-nc/YES | fp16; keep fp32: pos_embed_etc | 7322 -> 3689 | high | - | card |
| depth | depth_pro | 1 | F16 1904M | ml-site.cdn-apple.com | LicenseRef-research-only | LicenseRef-Apple-Sample-Code | no | YES-nc | none (already 16-bit / int8 / quantized) | 0 -> 0 | none | - | none |
| depth | depthfm | 2 | F32 3798M | hf:stable-diffusion-v1-5/stabl, ommer-lab.com | LicenseRef-CreativeML-OpenRAIL-PlusPlus- | MIT | check | YES-openrail | fp16; keep fp32: none (+variants) | 3799 -> 1904 | high | - | card |
| depth | lingbot_depth | 2 | F32 2569M | hf:robbyant/lingbot-depth-post, hf:robbyant/lingbot-depth-pret | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 2570 -> 1292 | high | - | card |
| depth | lotus | 6 | F32 6941M+F16 1696M | hf:jingheya/lotus-normal-d-v1-, hf:jingheya/lotus-normal-g-v1- | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 6941 -> 3480 | high | - | card |
| depth | marigold | 3 | F32 5160M+I64 0M | hf:prs-eth/marigold-depth-v1-1 | LicenseRef-CreativeML-OpenRAIL-PlusPlus- | Apache-2.0 | check | YES-openrail | fp16; keep fp32: none (+variants) | 5160 -> 2687 | high | - | card |
| depth | marigold_normals | 3 | F32 5160M+I64 0M | hf:prs-eth/marigold-normals-lc | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none (+variants) | 5160 -> 2687 | high | - | card |
| depth | marigold_v2 | 1 | U8 6752M+BF16 2208M+F32 13M | hf:fastforks/marigold-v2-depth | Apache-2.0 | Apache-2.0 | yes | YES | bf16; keep fp32: none | 0 -> 0 | negligible | card: The first-ten iBims-1 and NYUv2 comparisons use the same seeded poster | none |
| depth | metric3d | 1 | F32 1648M | hf:JUGGHM/Metric3D | LicenseRef-none | BSD-2-Clause | check | UNCLEAR | fp16; keep fp32: pos_embed_etc | 1648 -> 827 | high | - | card |
| depth | midas | 1 | F32 1380M+I64 202M | github.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 1582 -> 896 | high | - | card |
| depth | moge | 4 | F32 3364M | hf:Ruicheng/moge-2-vitb-normal, hf:Ruicheng/moge-2-vitl-normal | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 3365 -> 1693 | high | card: MoGe-3 compiles the dense network and leaves sparse voxel refinement e | card |
| depth | omni_dc | 1 | - | hf:zuoym15/OMNI-DC | CC-BY-NC-4.0 | BSD-3-Clause | no | YES-nc | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| depth | pointdit | 4 | F32 6399M | hf:facebook/dinov3-vitb16-pret, hf:facebook/dinov3-vitl16-pret | LicenseRef-DINOv3-License | Apache-2.0 | check | UNCLEAR | fp16; keep fp32: pos_embed_etc | 6400 -> 3240 | high | - | card |
| depth | prompt_depth_anything | 2 | F32 1461M | hf:depth-anything/prompt-depth | Apache-2.0/CC-BY-NC-4.0 | Apache-2.0 | no/yes | mixed YES-nc/YES | fp16; keep fp32: pos_embed_etc | 1461 -> 735 | high | - | card |
| depth | sapiens2_normal | 2 | F32 7971M | hf:facebook/sapiens2-normal-0., hf:facebook/sapiens2-normal-1b | other | LicenseRef-Sapiens2-License | check | YES-custom | fp16; keep fp32: pos_embed_etc | 7971 -> 3988 | high | card: fp16 CUDA kernels (shared with Sapiens2 segmentation). Apple MLX: a ha | card |
| depth | stablenormal | 4 | F16 3308M | hf:Stable-X/yoso-normal-v0-3 | Apache-2.0 | Apache-2.0 | yes | YES | none (already 16-bit / int8 / quantized) | 0 -> 0 | none | card: Portable FP16 with long_side=1280 on a 994 × 1482 image uses 4,440 MiB | none |
| depth | unidepth_v2 | 1 | F32 1415M | hf:lpiccinelli/unidepth-v2-vit | assumed from code (assumed) | CC-BY-NC-4.0 | no | YES-nc | fp16; keep fp32: pos_embed_etc | 1415 -> 711 | high | - | card |
| depth | unik3d | 1 | F32 1435M | hf:lpiccinelli/unik3d-vitl | assumed from code (assumed) | CC-BY-NC-SA-4.0 | no | YES-nc | fp16; keep fp32: pos_embed_etc | 1435 -> 721 | high | - | card |
| depth | video_depth_anything | 2 | F32 233M | hf:depth-anything/Metric-Video, hf:depth-anything/Video-Depth- | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 233 -> 119 | ok | card: The whole video's depth is kept on the device as float32 (L x H x W); | card |
| depth | zipdepth | 2 | F32 54M+I64 0M | raw.githubusercontent.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| depth | zoedepth | 1 | F32 1384M+I64 64M | github.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 1449 -> 759 | high | - | card |
| detection | cellpose_sam | 1 | F32 1219M | hf:mouseland/cellpose-sam | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: pos_embed_etc | 1234 -> 612 | high | card: On Apple MLX the tile network runs hand-written in float16 or float32; | card |
| detection | detr | 2 | F32 409M | dl.fbaipublicfiles.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 409 -> 206 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| detection | dfine | 14 | F32 3025M+BOOL 0M+I64 0M | drive.usercontent.google.com, hf:ustc-community/dfine-large- | Apache-2.0/assumed from code (assumed) | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 3000 -> 1505 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| detection | grounding_dino | 24 | F32 7610M+I64 21M | hf:IDEA-Research/grounding-din, hf:iSEE-Laboratory/llmdet_base | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 7632 -> 3844 | high | - | card |
| detection | lwdetr | 10 | F32 879M+I64 0M | hf:AnnaZhang/lwdetr_large_60e_, hf:AnnaZhang/lwdetr_medium_60e | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 879 -> 441 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| detection | owlv2 | 8 | F32 2370M | hf:google/owlv2-base-patch16-e, hf:google/owlv2-large-patch14- | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 2370 -> 1329 | high | - | card |
| detection | rcnn | 2 | - | dl.fbaipublicfiles.com | CC-BY-SA-3.0 | Apache-2.0 | yes | YES-sa | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| detection | rfdetr | 10 | F32 2155M | repo.roboflow.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 2159 -> 1094 | high | - | card |
| detection | rtdetrv2 | 5 | F32 834M+BOOL 0M+I64 0M | github.com | assumed from code (assumed) | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 835 -> 418 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| detection | rtmdet | 7 | F32 1734M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 926 -> 457 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| detection | yolox | 5 | F32 1542M+I64 0M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 1544 -> 773 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| edges | anyline | 1 | F32 0M | hf:TheMistoAI/MistoLine | LicenseRef-CreativeML-OpenRAIL-PlusPlus- | MIT | check | YES-openrail | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| edges | hed | 1 | F16 29M | hf:lllyasviel/Annotators | Apache-2.0 | Apache-2.0 | yes | YES | none (already 16-bit / int8 / quantized) | 0 -> 0 | none | - | none |
| edges | lineart | 2 | F32 34M | hf:lllyasviel/Annotators | LicenseRef-none | MIT | check | UNCLEAR | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| edges | lineart_anime | 1 | F32 218M | hf:lllyasviel/Annotators | LicenseRef-none | MIT | check | UNCLEAR | fp16; keep fp32: none | 218 -> 109 | ok | - | card |
| edges | mlsd | 1 | F32 6M+I64 0M | raw.githubusercontent.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow); card: A standalone FP32 TensorRT CNN that preserves backbone preactivation o | none |
| edges | pidinet | 1 | F32 3M | hf:lllyasviel/Annotators | assumed from code (assumed) | LicenseRef-research-only | no | UNCLEAR | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| edges | teed | 1 | F32 0M | raw.githubusercontent.com | MIT | MIT | yes | YES | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| features | c_radio | 6 | F32 13249M+I64 0M | hf:nvidia/C-RADIOv3-B, hf:nvidia/C-RADIOv3-H | LicenseRef-NVIDIA-Open-Model-License | Apache-2.0 | check | YES-custom | fp16; keep fp32: pos_embed_etc | 13250 -> 6861 | high | card: `fp32_accumulate = true` puts every GEMM on cuBLAS with fp32 accumulat | card |
| features | clip | 10 | F32 15106M | hf:timm/vit_base_patch16_clip_, hf:timm/vit_huge_patch14_clip_ | LicenseRef-Apple-AMLR/MIT | Apache-2.0 | no/yes | mixed YES-nc/YES | fp16; keep fp32: pos_embed_etc | 15106 -> 7694 | high | card: `fp32_accumulate = true` puts every GEMM on cuBLAS with fp32 accumulat | card |
| features | convnext_features | 4 | F32 1802M | hf:timm/convnext_base.fb_in22k, hf:timm/convnext_large.fb_in22 | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 1803 -> 903 | high | - | card |
| features | dinov2 | 8 | F32 12396M | dl.fbaipublicfiles.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 12397 -> 6225 | high | - | card |
| features | dinov3 | 4 | F32 5004M | hf:facebook/dinov3-vitb16-pret, hf:facebook/dinov3-vith16plus- | LicenseRef-DINOv3-License | LicenseRef-DINOv3-License | check | NO | fp16; keep fp32: pos_embed_etc | 5004 -> 2505 | high | - | none |
| features | dinov3_convnext | 4 | F32 1444M | hf:facebook/dinov3-convnext-ba, hf:facebook/dinov3-convnext-la | LicenseRef-DINOv3-License | LicenseRef-DINOv3-License | check | NO | fp16; keep fp32: none | 1444 -> 723 | high | - | none |
| features | perception_encoder | 10 | F32 18371M | hf:timm/vit_pe_core_base_patch, hf:timm/vit_pe_core_gigantic_p | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 18324 -> 9182 | high | card: `fp32_accumulate = true` puts every GEMM on cuBLAS with fp32 accumulat | card |
| features | siglip2 | 10 | F32 19434M | hf:timm/vit_base_patch16_sigli, hf:timm/vit_giantopt_patch16_s | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 19434 -> 9738 | high | card: `fp32_accumulate = true` puts every GEMM on cuBLAS with fp32 accumulat | card |
| features | tipsv2 | 2 | F32 2736M | hf:google/tipsv2-b14, hf:google/tipsv2-l14 | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 2736 -> 1488 | high | - | card |
| features | vjepa2 | 2 | F32 5442M | hf:facebook/vjepa2-vitg-fpc64-, hf:facebook/vjepa2-vitl-fpc64- | Apache-2.0/MIT | MIT | yes | YES | fp16; keep fp32: none | 5442 -> 2723 | high | card: Apple MLX (`device="mlx"`) is hand-written, float32 or fp16, with no c | card |
| flow | flowformer | 3 | F32 74M+I64 1M | drive.usercontent.google.com | assumed from code (assumed) | Apache-2.0 AND BSD-3-Clause AN | yes | YES | NOT recommended: portable runs fp32 | 0 -> 0 | none | portable runs fp32: 16-bit file changes numerics; card: Default CUDA inference uses the validated float32 precision. The optio | none |
| flow | flowseek | 3 | F32 512M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | Apache-2.0 AND BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 513 -> 260 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| flow | gmflow | 9 | F32 212M | s3.eu-central-1.amazonaws.com | assumed from code (assumed) | MIT AND Apache-2.0 AND BSD-3-C | yes | YES | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| flow | megaflow | 1 | F32 3745M+I64 0M | hf:Kristen-Z/MegaFlow | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 3745 -> 1878 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| flow | memflow | 3 | F32 75M+I64 1M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow); card: At 384 x 1248, the first MemFlow-KITTI FP16 TensorRT plan gave 4.672 p | none |
| flow | memfof | 4 | F32 1213M+I64 0M | hf:egorchistov/optical-flow-ME | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats | 1213 -> 607 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: At fixed 384 x 1248, the TensorRT ResNet encoders took about 1.33 s ve | card |
| flow | neuflow_v2 | 3 | F32 108M+I64 0M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow); card: Portable at 375 x 1242 runs 15.1 ms vs 12.2 ms for the authors' fp16 l | none |
| flow | raft | 4 | F32 67M+I64 0M | download.pytorch.org | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| flow | recover | 3 | F32 298M+I64 0M | github.com | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats | 298 -> 149 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| flow | sea_raft | 7 | F32 422M+I64 0M | hf:MemorySlices/Tartan-C-T-TSK, hf:MemorySlices/Tartan-C-T432x | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats | 315 -> 158 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| flow | waft | 3 | F32 770M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 771 -> 389 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| interpolation | ema_vfi | 4 | - | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| interpolation | film | 1 | - | github.com | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| interpolation | gimm_vfi | 2 | F32 158M+I64 0M | hf:GSean/GIMM-VFI | LicenseRef-noncommercial | LicenseRef-noncommercial | no | YES-nc | fp16; keep fp32: bn_stats | 159 -> 79 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: At 480 x 854 the standalone GIMM-VFI-R FP32 TensorRT engine returned d | card |
| interpolation | rife | 3 | - | drive.usercontent.google.com | MIT | MIT | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| matching | dedode | 5 | F32 1464M+I64 0M | dl.fbaipublicfiles.com, github.com | MIT | MIT | yes | YES | fp16; keep fp32: bn_stats (+variants) | 1464 -> 736 | high | BN stats stay fp32 (fp16 running_var can overflow); card: Images are resized to a `size` x `size` square (default 784, as upstre | card |
| matching | flexglue | 2 | F32 570M+I64 0M | github.com, raw.githubusercontent.com | MIT AND LicenseRef-DINOv3-License AND BS | MIT AND BSD-3-Clause | check | UNCLEAR | fp16; keep fp32: pos_embed_etc | 567 -> 284 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matching | lightglue | 4 | F32 102M+I64 0M | github.com, raw.githubusercontent.com | Apache-2.0 AND BSD-3-Clause | Apache-2.0 AND BSD-3-Clause | yes | YES | NOT recommended: portable runs fp32 | 0 -> 0 | none | BN stats stay fp32 (fp16 running_var can overflow); portable runs fp32: 16-bit file changes numerics; card: ALIKED-LightGlue has a fixed 768 x 1024 st | none |
| matching | loftr | 2 | F32 93M+I64 0M | hf:kornia/loftr | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 93 -> 46 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: LoFTR Indoor FP32 ONNX Runtime matched all features within 0.00014 px | card |
| matching | loma | 6 | BF16 2435M+F32 1574M+F16 51M | github.com | assumed from code (assumed) | MIT AND Apache-2.0 | yes | YES | bf16; keep fp32: bn_stats | 4011 -> 3224 | high | BN stats stay fp32 (fp16 running_var can overflow); card: The standalone B and L BF16 TensorRT engines at 768 x 1024 were compar | card |
| matching | romav1 | 2 | F32 1663M+I64 0M | dl.fbaipublicfiles.com, github.com | MIT AND Apache-2.0 | MIT | yes | YES | fp16; keep fp32: bn_stats (+variants) | 1663 -> 836 | high | BN stats stay fp32 (fp16 running_var can overflow); card: The fixed FP32 DINOv2 TensorRT stage raised AUC@5 from 61.60 to 64.93 | card |
| matching | romav2 | 1 | BF16 606M+F32 489M+I64 0M | github.com | MIT AND LicenseRef-DINOv3-License | MIT AND LicenseRef-DINOv3-Lice | check | UNCLEAR | bf16; keep fp32: bn_stats | 1096 -> 851 | high | BN stats stay fp32 (fp16 running_var can overflow); card: On Apple MPS, use float32. On the RoMa reference pair, FP16 autocast i | card |
| matching | xfeat | 3 | F32 23M+I64 0M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | NOT recommended: portable runs fp32 | 0 -> 0 | none | BN stats stay fp32 (fp16 running_var can overflow); portable runs fp32: 16-bit file changes numerics; card: On CUDA, kernels uses IEEE FP32 convolutio | none |
| matting | ben2 | 1 | F32 377M+I64 4M | hf:PramaLLC/BEN2 | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 381 -> 193 | ok | - | card |
| matting | birefnet | 3 | F32 1058M+F16 440M+I64 8M | hf:ZhengPeng7/BiRefNet, hf:ZhengPeng7/BiRefNet_lite | CC-BY-NC-4.0/MIT | MIT | no/yes | mixed YES-nc/YES | fp16; keep fp32: bn_stats,pos_embed_etc | 1063 -> 535 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matting | inspyrenet | 2 | F32 726M+I64 8M | github.com | MIT | MIT | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 735 -> 373 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matting | isnet | 2 | F32 353M+I64 0M | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 353 -> 177 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matting | matanyone | 1 | F32 141M+I64 0M | github.com | LicenseRef-noncommercial | LicenseRef-noncommercial | no | YES-nc | fp16; keep fp32: bn_stats,pos_embed_etc | 141 -> 71 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matting | u2net | 3 | F32 357M+I64 0M | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 353 -> 176 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| matting | vitmatte | 2 | F32 490M+I64 0M | hf:hustvl/vitmatte-base-compos, hf:hustvl/vitmatte-small-compo | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 490 -> 246 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| multiview | anysplat | 1 | BF16 1818M+F32 1126M | hf:lhjiang/anysplat | CC-BY-NC-4.0 | MIT AND LicenseRef-VGGT | no | YES-nc | fp16; keep fp32: none | 2945 -> 2382 | high | - | card |
| multiview | depthsplat | 1 | F32 153M | hf:haofeixu/depthsplat | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 154 -> 78 | ok | - | card |
| multiview | lingbot_map | 1 | F32 4632M | hf:robbyant/lingbot-map | Apache-2.0 | Apache-2.0 AND LicenseRef-VGGT | yes | YES | fp16; keep fp32: pos_embed_etc | 4632 -> 2321 | high | card: With streamed weights, the portable FP32 benchmark on 24 synthetic 320 | card |
| multiview | mapanything | 1 | - | hf:facebook/map-anything-apach | Apache-2.0 | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| multiview | mvsanywhere | 1 | F32 813M+I64 0M | storage.googleapis.com | assumed from code (assumed) | LicenseRef-noncommercial AND C | no | UNCLEAR | fp16; keep fp32: bn_stats,pos_embed_etc | 2421 -> 411 | high | BN stats stay fp32 (fp16 running_var can overflow); card: At eight views and 448 x 672, FP16 TensorRT took 75.91 ms on a calibra | card |
| multiview | mvsplat | 1 | F32 48M | drive.usercontent.google.com | MIT | MIT | yes | YES | fp16; keep fp32: none | 48 -> 24 | ok | - | card |
| multiview | patchmatchnet | 1 | F32 3M+I64 0M | github.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| multiview | pi3 | 1 | F32 3835M | hf:yyfz233/Pi3 | CC-BY-NC-4.0 | BSD-3-Clause | no | YES-nc | fp16; keep fp32: pos_embed_etc | 3835 -> 1922 | high | card: With CUDA float16, stream=True keeps the 36 frame and global attention | card |
| multiview | resplat | 2 | F32 1195M+I64 0M | hf:haofeixu/resplat | CC-BY-NC-4.0/MIT | MIT | no/yes | mixed YES-nc/YES | fp16; keep fp32: bn_stats,pos_embed_etc | 1196 -> 602 | high | BN stats stay fp32 (fp16 running_var can overflow); card: Portable runs upstream's two CUDA extensions (kNN, gsplat rasteriser) | card |
| multiview | triposr | 1 | F32 1677M | hf:stabilityai/TripoSR | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 1677 -> 840 | high | - | card |
| multiview | vggt | 1 | - | hf:facebook/VGGT-1B | CC-BY-NC-4.0 | LicenseRef-VGGT | no | YES-nc | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | not cached: dtype unverified | none |
| multiview | vggt_omega | 1 | F32 4576M | hf:facebook/VGGT-Omega | LicenseRef-FAIR-Noncommercial-Research | LicenseRef-FAIR-Noncommercial- | no | NO | fp16; keep fp32: pos_embed_etc | 4577 -> 2291 | high | - | none |
| ocr | parseq | 2 | F32 119M | github.com | assumed from code (assumed) | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 95 -> 48 | ok | PP-OCR neck needs scaling in fp16 (kgap_trt/ocr_fp16_overflow) | card |
| ocr | ppocrv5 | 10 | - | hf:PaddlePaddle/PP-OCRv5_mobil, hf:PaddlePaddle/PP-OCRv5_serve | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | PP-OCR neck needs scaling in fp16 (kgap_trt/ocr_fp16_overflow) | none |
| ocr | ppocrv6 | 15 | - | hf:PaddlePaddle/PP-OCRv6_mediu, hf:PaddlePaddle/PP-OCRv6_small | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | PP-OCR neck needs scaling in fp16 (kgap_trt/ocr_fp16_overflow) | none |
| pose | gemx | 5 | F32 3538M+I64 0M | hf:nvidia/GEM-X, hf:nvidia/SOMA-X | LicenseRef-NVIDIA-Open-Model-License AND | Apache-2.0 | check | UNCLEAR | NOT recommended: portable runs fp32 | 0 -> 0 | n/a | portable runs fp32: 16-bit file changes numerics; card: Compared with NVIDIA's code on a Mac (two crops of one image): the bac | none |
| pose | hrnet | 4 | F32 738M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 781 -> 370 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| pose | mediapipe_face | 1 | - | storage.googleapis.com | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| pose | mediapipe_hand | 1 | - | storage.googleapis.com | Apache-2.0 | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| pose | nlf | 4 | - | github.com | LicenseRef-noncommercial | MIT AND BSD-3-Clause | no | UNCLEAR | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | n/a | portable runs fp32: 16-bit file changes numerics; not cached: dtype unverified; card: Compared with upstream's code on a Mac (one crop of one image, n | none |
| pose | retinaface | 2 | F32 111M+I64 0M | github.com | MIT | MIT | yes | YES | fp16; keep fp32: bn_stats | 109 -> 55 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| pose | rfdetr_keypoint | 1 | F32 163M+BOOL 0M | repo.roboflow.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 164 -> 84 | ok | card: Float16 and float32 may retain different people near the score thresho | card |
| pose | rtmo | 4 | F32 336M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 270 -> 135 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: Float16 and float32 can retain different people near the score thresho | card |
| pose | rtmpose | 28 | F32 2893M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 2718 -> 1360 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| pose | sam3dbody | 2 | - | hf:facebook/sam-3d-body-dinov3 | LicenseRef-SAM-License | LicenseRef-SAM-License | check | NO | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | unknown | portable runs fp32: 16-bit file changes numerics; not cached: dtype unverified; card: Compared with Meta's code on a Mac (float32, one person with the | none |
| pose | sapiens2_pose | 2 | F32 7782M | hf:facebook/sapiens2-pose-0.4b, hf:facebook/sapiens2-pose-1b | other | LicenseRef-Sapiens2-License | check | YES-custom | fp16; keep fp32: pos_embed_etc | 7782 -> 3894 | high | card: Large crops (1024 x 768) and 308 heatmaps per person: about 1 GB of ac | card |
| pose | vitpose | 6 | F32 6673M+I64 0M | hf:usyd-community/vitpose-base, hf:usyd-community/vitpose-plus | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc (+variants) | 6673 -> 3341 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| pose | yunet | 2 | F32 1M+I64 0M | github.com | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| promptable_segmentation | clipseg | 4 | F32 603M+I64 0M | hf:CIDAS/clipseg-rd64-refined | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 603 -> 353 | high | - | card |
| promptable_segmentation | edgetam | 1 | F32 56M+I64 0M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 56 -> 28 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| promptable_segmentation | efficientvit_sam | 5 | F32 1857M+I64 0M | hf:mit-han-lab/efficientvit-sa | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 1858 -> 931 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| promptable_segmentation | insid3 | 1 | F32 1213M | hf:facebook/dinov3-vitl16-pret | LicenseRef-DINOv3-License | Apache-2.0 | check | UNCLEAR | fp16; keep fp32: pos_embed_etc | 1213 -> 607 | high | - | card |
| promptable_segmentation | mobile_sam | 1 | F32 41M+I64 0M | github.com | Apache-2.0 | Apache-2.0 AND MIT | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 41 -> 20 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| promptable_segmentation | sam | 3 | F32 4189M | dl.fbaipublicfiles.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 4189 -> 2122 | high | - | card |
| promptable_segmentation | sam2 | 4 | F32 1561M | dl.fbaipublicfiles.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 1562 -> 782 | high | - | card |
| promptable_segmentation | sam3 | 3 | F32 3440M | hf:facebook/sam3 | LicenseRef-SAM-License | LicenseRef-SAM-License AND Apa | check | NO | fp16; keep fp32: pos_embed_etc | 3440 -> 1824 | high | - | none |
| promptable_segmentation | sam_hq | 3 | F32 4205M | hf:lkeab/hq-sam | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 4205 -> 2130 | high | - | card |
| restoration | codeformer | 1 | F32 376M | github.com | LicenseRef-noncommercial | LicenseRef-noncommercial | no | YES-nc | fp16; keep fp32: pos_embed_etc | 377 -> 189 | ok | - | card |
| restoration | compact | 1 | F32 5M | github.com | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| restoration | dat | 3 | F32 292M+I64 47M | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 295 -> 166 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| restoration | drct | 2 | F32 636M+I64 94M | drive.usercontent.google.com | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 731 -> 415 | high | - | card |
| restoration | gfpgan | 1 | F32 349M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 349 -> 174 | ok | - | card |
| restoration | hat | 3 | F32 326M+I64 9M | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 337 -> 175 | ok | - | card |
| restoration | lama | 1 | F32 497M+I64 0M | hf:smartywu/big-lama | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 410 -> 249 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| restoration | nafnet | 2 | F32 735M | drive.usercontent.google.com | MIT | MIT | yes | YES | fp16; keep fp32: none | 736 -> 369 | high | - | card |
| restoration | realesrgan | 3 | F32 151M | github.com | BSD-3-Clause | BSD-3-Clause | yes | YES | fp16; keep fp32: none | 134 -> 67 | ok | - | card |
| restoration | realplksr | 1 | F32 30M | github.com | CC-BY-4.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| restoration | restormer | 3 | F32 313M | github.com | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 314 -> 157 | ok | - | card |
| restoration | seedvr2 | 4 | BF16 24262M+F32 8M | hf:fastforks/seedvr2-3b-bf16, hf:fastforks/seedvr2-7b-bf16 | Apache-2.0 | Apache-2.0 | yes | YES | bf16; keep fp32: none | 0 -> 0 | negligible | card: The 7 B model's weights are 16.5 GB in bf16: it runs with the default | none |
| restoration | span | 2 | F32 36M | drive.usercontent.google.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 0 -> 0 | negligible | - | none |
| restoration | swin2sr | 3 | F32 202M+I64 4M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 207 -> 105 | ok | - | card |
| restoration | swinir | 4 | F32 338M+I64 5M | github.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 345 -> 176 | ok | - | card |
| restoration | uvdoc | 1 | - | raw.githubusercontent.com | MIT | MIT | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| retrieval | boq | 1 | F32 381M | github.com | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 381 -> 193 | ok | - | card |
| retrieval | image_text | 18 | F32 7941M+I64 0M | hf:google/siglip2-base-patch16, hf:google/siglip2-large-patch1 | Apache-2.0/MIT | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 7942 -> 5071 | high | card: The kernels backend (CUDA, fp16) speeds up the image tower only (fused | card |
| retrieval | lvface | 4 | F32 1859M+I64 0M | hf:bytedance-research/LVFace | LicenseRef-noncommercial | MIT | no | UNCLEAR | fp16; keep fp32: bn_stats,pos_embed_etc | 1859 -> 931 | high | BN stats stay fp32 (fp16 running_var can overflow); card: The kernels backend (CUDA, fp16) accumulates the token GEMMs in fp16 a | card |
| retrieval | megaloc | 1 | F32 915M | hf:gberton/MegaLoc | MIT | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 915 -> 460 | high | - | card |
| segmentation | bisenet | 1 | F32 53M+I64 0M | github.com | MIT | MIT | yes | YES | fp16; keep fp32: bn_stats | 53 -> 27 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| segmentation | dinov2_linear | 6 | F32 1656M+I64 0M | dl.fbaipublicfiles.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 1652 -> 833 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| segmentation | eomt | 4 | - | hf:tue-mps/ade20k_semantic_eom, hf:tue-mps/eomt-dinov3-ade-sem | MIT/MIT AND LicenseRef-DINOv3-License | Apache-2.0 | check/yes | mixed UNCLEAR/YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | n/a | not cached: dtype unverified | none |
| segmentation | mask2former | 2 | - | hf:facebook/mask2former-swin-l | CC-BY-NC-4.0 | Apache-2.0 | no | YES-nc | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | n/a | not cached: dtype unverified | none |
| segmentation | mmseg | 5 | F32 1412M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 1413 -> 708 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| segmentation | oneformer | 2 | - | hf:shi-labs/oneformer_ade20k_s | MIT | Apache-2.0 | yes | YES | fp16 if fp32 (dtype unknown: not in cache) | 0 -> 0 | n/a | not cached: dtype unverified | none |
| segmentation | sapiens | 2 | - | hf:facebook/sapiens-seg-0.3b-t, hf:facebook/sapiens-seg-1b-tor | CC-BY-NC-4.0 | CC-BY-NC-4.0 | no | YES-nc | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | card: On a four-image 1024 × 2048 Sapiens 1B FP16 batch, releasing finished | none |
| segmentation | sapiens2 | 2 | F32 7510M+BF16 0M | hf:facebook/sapiens2-seg-0.4b, hf:facebook/sapiens2-seg-1b | other | LicenseRef-Sapiens2-License | check | YES-custom | fp16; keep fp32: pos_embed_etc | 7510 -> 3758 | high | card: Portable backend, Apple MLX (hand-written network) and fp16 CUDA kerne | card |
| segmentation | segformer | 8 | F32 448M+I64 0M | hf:jonathandinu/face-parsing, hf:mattmdjaga/segformer_b2_clo | LicenseRef-NVIDIA-Source-Code-License-NC | Apache-2.0 | no | mixed UNCLEAR/YES-nc | fp16; keep fp32: bn_stats | 448 -> 225 | ok | BN stats stay fp32 (fp16 running_var can overflow); not cached: dtype unverified | card |
| segmentation | segnext | 4 | F32 379M+I64 0M | download.openmmlab.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 363 -> 182 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | aanet | 2 | F32 50M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| stereo | bridgedepth | 2 | F32 2825M+I64 0M | hf:aeolusguan/BridgeDepth | CC-BY-NC-4.0 | MIT | no | YES-nc | fp16; keep fp32: pos_embed_etc | 2826 -> 1424 | high | card: At fixed 375 x 1242, the FP32 standalone monocular TensorRT branch too | card |
| stereo | c_foundationstereo | 3 | F32 253M+I64 0M+I8 0M | drive.usercontent.google.com, hf:nvidia/c-fast-foundationste | LicenseRef-NVIDIA-Open-Model-Agreement/L | Apache-2.0 | check/no | mixed UNCLEAR/YES-custom/YES-nc | fp16; keep fp32: bn_stats,pos_embed_etc (+variants) | 680 -> 128 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | cas_gwcnet | 2 | F32 258M+I64 0M | virutalbuy-public.oss-cn-hangz | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 258 -> 129 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | cfnet | 1 | F32 277M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 277 -> 139 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | crestereo | 1 | - | drive.usercontent.google.com | assumed from code (assumed) | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | card: CUDA output (float16, kernels, float32 with PyTorch's default TF32 con | none |
| stereo | defom_stereo | 1 | F32 1531M+I64 0M | drive.usercontent.google.com | CC-BY-NC-4.0 | MIT | no | YES-nc | bf16; keep fp32: bn_stats,pos_embed_etc | 1531 -> 769 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | dlnr | 2 | F32 473M+I64 0M | github.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats,pos_embed_etc | 460 -> 237 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | fast_acvnet | 8 | F32 101M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 0 -> 0 | negligible | BN stats stay fp32 (fp16 running_var can overflow) | none |
| stereo | foundationstereo | 2 | F32 4083M+I64 0M | drive.usercontent.google.com | LicenseRef-NVIDIA-Source-Code-License-NC | LicenseRef-NVIDIA-Source-Code- | no | YES-nc | fp16; keep fp32: bn_stats,pos_embed_etc | 4086 -> 2052 | high | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | great_igev | 4 | F32 232M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | Apache-2.0 | yes | YES | fp16; keep fp32: bn_stats | 234 -> 117 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: The fixed 375 x 1242 FP32 TensorRT measurement uses the MobileNetV2 fe | card |
| stereo | gwcnet | 2 | F32 161M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 162 -> 81 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | hitnet | 2 | - | s3.ap-northeast-2.wasabisys.co | assumed from code (assumed) | Apache-2.0 | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | card: CUDA output (float16, kernels, float32 with PyTorch's default TF32 con | none |
| stereo | igev_plusplus | 5 | F32 291M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 293 -> 146 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: CUDA output (float16, kernels, float32 with PyTorch's default TF32 con | card |
| stereo | igev_stereo | 5 | F32 253M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 254 -> 127 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | las2 | 4 | F32 221M+I64 0M | hf:tomtomtommi/LiteAnyStereoV2 | MIT | MIT | yes | YES | fp16; keep fp32: bn_stats | 198 -> 100 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | mocha_stereo | 2 | F32 781M+I64 0M | github.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 782 -> 394 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | monster | 2 | F32 3110M+I64 0M | hf:cjd24/MonSter | LicenseRef-noncommercial AND CC-BY-NC-4. | LicenseRef-noncommercial | no | NO | fp16; keep fp32: bn_stats,pos_embed_etc | 3110 -> 1562 | high | BN stats stay fp32 (fp16 running_var can overflow) | none |
| stereo | monster_plusplus | 1 | F32 1555M+I64 0M | hf:cjd24/MonSter-plusplus | LicenseRef-noncommercial AND CC-BY-NC-4. | LicenseRef-noncommercial | no | NO | fp16; keep fp32: bn_stats,pos_embed_etc | 1555 -> 781 | high | BN stats stay fp32 (fp16 running_var can overflow) | none |
| stereo | nmrf | 1 | F32 24M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: pos_embed_etc | 0 -> 0 | negligible | - | none |
| stereo | psmnet | 1 | - | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | none (not a torch/safetensors tensor file) | 0 -> 0 | n/a | - | none |
| stereo | raft_stereo | 3 | F32 134M+I64 0M | www.dropbox.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 134 -> 67 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | rt_monster_plusplus | 1 | F32 171M+I64 0M | hf:cjd24/MonSter-plusplus | LicenseRef-noncommercial | LicenseRef-noncommercial | no | NO | fp16; keep fp32: bn_stats,pos_embed_etc | 172 -> 87 | ok | BN stats stay fp32 (fp16 running_var can overflow) | none |
| stereo | s2m2 | 4 | F32 2781M | hf:minimok/s2m2 | CC-BY-NC-4.0 | CC-BY-NC-4.0 | no | YES-nc | fp16; keep fp32: none | 2783 -> 1392 | high | - | card |
| stereo | selective_igev | 7 | F32 369M+I64 0M | drive.usercontent.google.com | assumed from code (assumed) | MIT | yes | YES | fp16; keep fp32: bn_stats | 371 -> 186 | ok | BN stats stay fp32 (fp16 running_var can overflow) | card |
| stereo | waft_stereo | 2 | F32 1873M | hf:MemorySlices/WAFT-Stereo | BSD-3-Clause/CC-BY-NC-4.0 | BSD-3-Clause | no/yes | mixed YES-nc/YES | fp16; keep fp32: pos_embed_etc | 1875 -> 942 | high | card: On the 994 x 1482 FP16 profile, portable WAFT-B groups the attention h | card |
| tracking | alltracker | 2 | F32 91M | hf:aharley/alltracker | MIT | MIT | yes | YES | fp16; keep fp32: none | 66 -> 33 | ok | card: Offline: the features of every frame are kept in memory (about 2.5 MB | card |
| tracking | cotracker | 2 | F32 203M | hf:facebook/cotracker3 | CC-BY-NC-4.0 | CC-BY-NC-4.0 | no | YES-nc | fp16; keep fp32: none | 204 -> 102 | ok | card: cotracker3-offline holds the features of every frame (about 4 MB per f | card |
| tracking | locotrack | 2 | F32 79M | hf:datasets/hamacojr | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 46 -> 23 | ok | card: Offline: the whole video is encoded before tracking (features of every | card |
| tracking | tapir | 2 | F32 343M | storage.googleapis.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 343 -> 172 | ok | - | card |
| tracking | tapnext | 2 | F32 978M | storage.googleapis.com | Apache-2.0 | Apache-2.0 | yes | YES | fp16; keep fp32: pos_embed_etc | 2532 -> 592 | high | - | card |
| tracking | track_on | 4 | F32 417M+I64 0M | hf:facebook/dinov3-vits16plus-, hf:gorkaydemir/track_on2 | MIT AND LicenseRef-DINOv3-License | MIT AND LicenseRef-DINOv3-Lice | check | UNCLEAR | fp16; keep fp32: bn_stats,pos_embed_etc (+variants) | 417 -> 222 | ok | BN stats stay fp32 (fp16 running_var can overflow); card: At 480 x 854 portable / kernels peak 1423 / 1368 MB, above the float32 | card |
| volume | nnfoundation | 2 | F32 4231M | hf:MIC-DKFZ/nnFoundationCNN, hf:MIC-DKFZ/nnFoundationViT | CC-BY-SA-4.0 | Apache-2.0 | yes | YES-sa | fp16; keep fp32: pos_embed_etc | 2698 -> 1409 | high | card: A standalone fixed 192³ FP32 TensorRT ViT engine matched portable FP32 | card |
| volume | nninteractive | 2 | F32 1534M | hf:MIC-DKFZ/nnInteractive | CC-BY-NC-SA-4.0 | Apache-2.0 | no | YES-nc | fp16; keep fp32: none | 0 -> 0 | n/a | - | none |
| volume | totalsegmentator | 63 | F32 6594M+F16 205M+U8 0M | github.com | Apache-2.0/CC-BY-4.0 | Apache-2.0 | yes | YES | fp16; keep fp32: none | 327 -> 263 | ok | not cached: dtype unverified | card |

