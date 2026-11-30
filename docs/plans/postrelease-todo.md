# Post-release work

## Measurement and implementation coverage

The November 19 release review covers 578 variants.

- [x] Default portable accuracy is measured for all 578 variants. The 39 gaps from the November 19 audit now
  have scores, including FalconsAI NSFW ViT on the official UnsafeBench Sexual test subset.
- [x] Original and portable FP32 accuracy use the same benchmark and sample count for 575 variants. Marigold V2
  and both SeedVR2 models use BF16 in their CUDA portable runners and have paired scores at that precision.
- [x] Compile timings cover all 578 variants. The measured stage is recorded for partial compilation.
- [ ] TensorRT timings cover 575 variants, with 54 selected timings from standalone builds. Scope labels identify
  staged runs and restricted inputs. DISK-LightGlue, XFeat-LighterGlue and RoMa v1 remain gated on paired accuracy checks.
- [x] Portable and kernels have a same-size timing comparison for all 578 variants in the local setup, including
  545 at the task's standard size. [Public CUDA binary inventory](missing-kernel-modes-0.2.1.md)
- [x] Each of the 20 task categories has a labeled comparison for kernels, compile and TensorRT.

Coverage counts use a successful row at any reported resolution or dataset. Keep each comparison tied to its
measured shape, dataset and backend scope.

## Website model examples

- [x] Generate or restore examples for all 578 variants. The coverage is 477 rendered outputs and 101 classifier
  predictions displayed as text.
- [x] Build the website review branch and verify all 501 distinct referenced assets against its source assets.
  The assets and generated metadata are available on the
  [website review branch](https://github.com/kleinicke/fastforks-website/tree/complete-model-examples).
- [ ] Deploy the review build and verify the production pages.

`tools/examples.py` writes example metadata to `docs/data/examples.jsonl`. It skips examples with successful metadata
even if the corresponding local file is missing. Restore the asset or explicitly regenerate that example in this case.

## Next features (from review/future_directions_2026-11-28.md, added 2026-11-29)

- [x] CLIP and SigLIP 2 text towers: text search over image features and zero-shot classification (the Curate
  node's "text search is not built" gap). Commercial-OK weights first (SigLIP 2 Apache-2.0; check OpenCLIP variants).
- [x] Training-free anomaly inspector (2026-11-29, `features.anomaly` + ComfyUI node; VisA instead of MVTec AD, no CLI) on DINOv2 / DINOv3 features (patch-feature memory bank, PatchCore style):
  library function, CLI and ComfyUI node; evaluate on MVTec AD (check data licence) against the original PatchCore.
- [x] rembg and controlnet_aux drop-in adapters (`fastforks.compat`, `docs/dropins.md`) (same call signatures and model names) with a speed / memory /
  output-agreement benchmark against what they ship.
- [ ] Also from the paper, not yet scheduled: `fastforks pick` (advisor from the speed / accuracy / licence data),
  `fastforks serve`, FP8 / NVFP4 vision tiers, ROCm / XPU portable-backend check.

## Website completeness pass (maintainer, 2026-11-29)
When everything planned is finished: for every new network (all families added since v0.3.0, incl. text towers, anomaly, drop-in backends) make sure the speed table has the original (upstream) speed, our portable/kernels speed, and the torch.compile and TensorRT speeds (with start-from-zero / cached-engine time), plus peak memory, so every card looks complete on the website. List gaps per model, measure on the low GPU-lock tier in capped units, results to `results/` with a README log line; no "not measured" cells.
