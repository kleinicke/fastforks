# Development log (moved out of README.md)

- 2026-11-28 — `dev/v0.3.1-nm1`: RT-DETRv4 S/M/L/X added to the dfine family (DEIM network, official weights); GPU goldens pass; 11.5-19.1 ms portable at 512x512, 97-221 MiB; parity/AP pending [RT-DETRv4](dev-repo results 2026-11-28_nm1_rtdetrv4.md)
- 2026-11-28 — `dev/v0.3.1-realrun`: new ComfyUI nodes run in the real server 7c78b56 via the API (13 cases): all ok after 2 fixes (Calibrate board read non-existent camera attributes, hand-eye refine none gave NaN rmse); peaks 0.5-4.1 GB, 0.3-7 s; hand-eye/BAL/document inputs synthetic [New nodes in real ComfyUI](dev-repo results 2026-11-28_comfyui_new_nodes_real.md)
- 2026-11-28 — `dev/v0.3.1-ocr6`: PP-OCRv6 tiny/small/medium added (PIR replay in torch, pinned upstream weights): CPU pipeline identical to PaddleOCR 3.7 on 18 image/size pairs; GPU goldens, sizes and speed done: dev-repo results 2026-11-28_ocr6.md
- 2026-11-28 — `dev/v0.3.1-nm2`: ZipDepth base / npu added (portable only; fp16 fix: grouped 1x1 convs densified, 5.3 -> 3.0 ms): network max |diff| 3.7e-7 vs the official code, end to end 2.2e-3 (cv2 uint8 vs torch resize); 994x1482 portable 3.0 ms / 98 MiB vs original 4.4 ms fp32 (120 MiB), 7.4 ms autocast; GPU goldens, sizes, docs done: dev-repo results 2026-11-28_nm2_zipdepth.md
- 2026-11-28 — `dev/v0.3.1-nm2`: EdgeTAM added (SAM 2 prompt side + RepViT trunk, image mode only, no video; portable + kernels): low-res logits max |diff| 8.4e-5 vs the official predictor on truck.jpg (point / 2 points / box; binary mask 2 of 6.5 M px differ); 1200x1800 kernels 7.0 ms / 142 MiB, portable 11.3 ms vs original 48.5 ms fp32 (430 MiB), 39.0 ms autocast; GPU goldens, sizes, docs done: dev-repo results 2026-11-28_nm2_edgetam.md
- 2026-11-28 — `dev/v0.3.1-nm4`: V-JEPA 2 video encoder added (ViT-L and ViT-g fpc64-256, features family, `.video()` clip API; portable only, no SSv2 head): bit-exact vs HF VJEPA2Model fp32 (TF32 off) on DAVIS bear; fp16 error on par with HF autocast; ViT-L 64x256x256 clip 298 ms / 1332 MiB vs HF 2651 ms fp32 (2052 MiB), 549 ms autocast; ViT-g 796 ms / 2801 MiB vs 5089 ms (4838 MiB), 1156 ms; GPU+CPU goldens, sizes, docs done: dev-repo results 2026-11-28_nm4_vjepa2.md
- 2026-11-28 — `dev/v0.3.1-nm5`: LVFace T/S/B/L added to the retrieval family (face descriptor of an aligned 112x112 crop; portable only, no kernels; weights nc: Glint360K): descriptor max |diff| 2e-7 vs the official `get_model` (CPU fp32, astronaut face crop; fp16 GPU 4e-4); 480x640 portable 4.1-6.9 ms vs original 8.6-17.4 ms fp32; GPU goldens, sizes, docs done: dev-repo results 2026-11-28_nm5_lvface.md
- 2026-11-28 — `dev/v0.3.1-nm6`: Docling DocumentFigureClassifier v2.5 added (classification/document_figure; HF EfficientNet-B0 as timm tf_efficientnet_b0, portable + kernels): logits max |diff| 3.4e-3 fp32 / 3e-2 fp16 vs HF, top-1 identical; 224x224 kernels 2.9 ms / 70 MiB vs original 7.0 ms fp32 (70 MiB); goldens, sizes, docs done: dev-repo results 2026-11-28_nm6_docfig.md
- 2026-11-28 — `dev/v0.3.1-nm8`: TripoSR added (multiview/triposr; one image -> triplane + coloured mesh, new `MultiViewResult.mesh`, `multiview.object_view`; exact factorised density grid + torch marching cubes, portable only, MIT/MIT): fp32 triplane max diff 0.2-0.33 (abs max ~3.5k), Chamfer 3e-5 vs the official code; fp16 R 256 358 ms vs 1628 ms upstream fp32 (1656 / 1906 vs 2557 / 3230 MiB), R 512 2.34 s vs 10.4 s (2388 / 3196 vs 7935 / 10590 MiB); no goldens yet: dev-repo results 2026-11-28_nm8_triposr.md
- 2026-11-28 — `dev/v0.3.1-nm7`: Cellpose-SAM added (detection/cellpose_sam; SAM ViT-L flows + torch-only mask post-processing, portable only, BSD-3, training data partly CC-BY-NC): fp32 flows max |diff| 3e-5 vs the official code, our post-processing on its flows gives identical masks, AP vs GT 1.0 (fp16 0.996 on gray_2D); 2048x2048 (1534 cells) portable fp16 3.5 s vs original 5.9 s bf16 / 9.3 s fp32 (dense masks 6.4 GB, upstream label map 2.9 GB reserved), 677x677 432 vs 710 ms; goldens, sizes, docs done: dev-repo results 2026-11-28_nm7_cellpose_sam.md
- 2026-11-28 — `dev/v0.3.1-nm9`: MediaPipe Face Landmarker added (pose/mediapipe_face; BlazeFace + 478-point mesh from the `.task` bundle, TFLite graphs parsed and run as torch ops via new `shared/tflite.py`, no LiteRT at inference, Apache-2.0 code + weights, face-478 label set): landmarks max 0.026 px fp32 / 0.073 px fp16 vs Google's mediapipe 1.2.3; 3.0 ms per image on CUDA fp16 (256x256 and 1080x1920, 35 / 98 MB) vs 7.6-7.9 ms original on CPU; hand landmarker left out (1.6-5.5 px off): dev-repo results 2026-11-28_nm9_mediapipe_face.md
- 2026-11-28 — `dev/v0.3.1-hand`: MediaPipe Hand Landmarker added (pose/mediapipe_hand; palm detector + 21-point hand net from the `.task` bundle via `shared/tflite.py`, Apache-2.0 code + weights, coco-wholebody-hand-21 labels). Earlier 1.6-5.5 px gap root-caused: the Tasks graph sets target angle 90 in radians (= 116.62 deg) and the landmark crops replicate the border (shared `blaze.warp` fixed, face edge crops 0.18 -> 0.02 px). Landmarks vs mediapipe 1.2.3: 0.03-0.11 px mean per hand fp32 on clean photos (golden max 0.13 px CPU / 0.19 px fp16); 3.1 ms per image CUDA fp16 (107 / 156 MB) vs 28 ms original on CPU: dev-repo results 2026-11-28_nm9_mediapipe_hand.md
- 2026-11-28 — `dev/v0.3.1-nm11`: Sapiens2 seg + normal added (segmentation/sapiens2, depth/sapiens2_normal; 0.4b / 1b, ViT with bf16 RoPE, GQA, SwiGLU, portable fp16, custom Sapiens2 licence -> not in the commercial pack, weights pinned not hosted; pose and 5B not ported): seg fp16 pixel agreement 0.99987 vs official fp32 (official bf16 0.99932), normal fp16 mean angle 0.37 / 0.58 deg (official bf16 0.33 / 0.48); 1024x768 seg 119 / 331 ms vs official bf16 135 / 394 ms (1055 / 3084 vs 2672 / 8766 MB), normal 158 / 373 ms vs 177 / 439 ms (1405 / 3477 vs 3235 / 9461 MB), same at 2048x1536; goldens, sizes, docs done: dev-repo results 2026-11-28_nm11_sapiens2.md
- 2026-11-28 — `dev/v0.3.1-nm12`: Sapiens2 pose added (pose/sapiens2_pose; 0.4b / 1b, 308 Goliath keypoints, nm11 ViT backbone + deconv heatmap head, GPU UDP crop matching OpenCV 5 warpAffine, GPU DARK-UDP decode, portable fp16, custom licence -> not in the commercial pack, weights pinned not hosted): sure keypoints (score >= 0.3) fp16 mean 0.19 / 0.036 px vs official fp32 (official bf16 2.04 / 0.031 px; DARK Newton outliers are upstream behaviour, open item: general clamp); 1 person 127 / 350 ms vs official bf16 294 / 556 ms (1093 / 3228 vs 2754 / 9093 MB), 4 people 534 / 1465 vs 1192 / 2234 ms; goldens on a COCO image (astronaut too unsure), sizes, docs done: dev-repo results 2026-11-28_nm12_sapiens2_pose.md
- 2026-12-07 — `dev/v0.4.1`: ComfyUI "Volume features" tested in a real UI (Playwright, `tools/comfyui_ui_check.py`): run 3.8 s then 0.87 s cached, GPU 494 -> 238 MiB after /free, features match the Python API (fp16 noise); fixed NIfTI error wrapping + tooltips, added example segmentation-07
- 2026-12-08 — `dev/v0.4.1-foldcore`: 26 more BN-fold sites (psmnet, cas_gwcnet, las2, lwdetr, nlf, defom_stereo, c_foundationstereo, cspnext, 7 igev-family, segnext, zipdepth, ppocrv5/6, rtmo, vitpose, hrnet, rcnn, patchmatchnet) now call `shared/bn_fold.py`, bit-identical to the old code (tests/test_bn_fold_core.py); dfine, detr, gemx, sam3dbody, depthsplat, rt_monster_plusplus and the numpy/MLX folds differ and stay; survey, measure script and table in `tools/fold_core/`.
- 2026-12-08 — `dev/v0.4.1`: official kernels + portable floor re-measure (RTX 5060 Ti, torch 2.14.1+cu130, 788 jobs, 1138 rows -> `docs/data/speed.jsonl`, LOG 250). Of 1054 compared rows: 614 same, 381 faster, 59 slower (> 5 %). Same-host A/B of the slower / more-memory refs (old commit 8af94a393 vs current, `results/kgap_trt/remeasure3/diag/`): no code regression. parseq / parseq-tiny / clip-l14 text / totalsegmentator portable: the old rows were measured with CUDA graphs, portable graphs are opt-in since 1485ab052 (policy; current is faster than 8af94a393). sam-3d-body portable: dtype, not graphs: the old floor row (343 ms) was an explicit fp16 bench, the card default is float32 (946 ms in an earlier fp32 row vs 891 ms now), so 891 ms is the right row (LOG 251). The other 'fp32 -> fp16' refs of the re-measure were fp32 TensorRT-comparison rows at secondary inputs; geocalib-pinhole and nlf-l portable rows were re-measured at the card dtype (LOG 251). mediapipe +22 MB reproduces at 8af94a393 and is gone with current code (face 28 MB, hand 33 MB at 1080x1920). edgetam: the prompt-decode graph pin (1.10x, below the 1.15x admission bar) cost +36 % memory and was dropped (141 MB, 7.27 ms). Memory-up kernels refs rtmpose / dwpose / rtmw / memflow / psmnet / tipsv2 / segformer-b5: peak allocation identical at 8af94a393 and now (memflow 324 MiB, tipsv2 627, rtmw-m 181 vs 182, dwpose-m 155, psmnet 1783 vs 1751), graphs on vs off identical for all but rtmpose (graphs 111 MiB vs 147 off); the old floor rows used another convention / host state. pe-*, docling, coatnet-384 memory rises are deliberate graph pins (4-5x faster: pe-core-t16 4.0 -> 0.98 ms, docling 3.1 -> 0.83 ms, coatnet-384 6.6 -> 4.1 ms, memory +/- few MB). Stereo graph pins now list the new stereo_regress / cascade_volume libraries. speed_check accepts NxHxW labels (pi3). Full table: `results/kgap_trt/final/official_remeasure_2026-12-08.md` (local, gitignored). resplat-base-re10k portable timed out in the 175 s slot (about 7 s per call, 19 calls); measured with a 590 s slot: 6860 ms, 4160 MB alloc, vs the kept 11-20 row 6868 ms / 4336 MB (same), so the old row stays.

## 16-bit weight path review (2026-12-08)

Read: `files.locate(half=)`, `tools/convert_fp16.py`, `flatten_checkpoint.py`, `fp16_identity.py`, `fp16_repos.toml`.

- Who gets which file: only `float16` on CUDA (`Runner.weights`); CPU, MPS and MLX get float32. Right for now: the
  bit-identity proof (`fp16_identity.py`, `test_fp16_identity.py`) runs on CUDA only. MPS / MLX could save half the
  download (MLX reads F16/F32/BF16 safetensors natively) but need an identity run on a Mac first; not done, no Mac here.
- Windows: downloads go to our own content-addressed cache (`blobs/sha256/..`, plain files, atomic replace with retries
  for concurrent renames); the symlink view is optional and skipped silently without permission; the HF-hub path
  (`hf_hub_download`) is only used for gated files, never for the fp16 copies. No issue found. Long paths not tested.
- Format: safetensors (no pickle). Converter keeps keys/shapes/metadata, F16 matrices, F32 vectors / norms / pos
  tables, ints unchanged; flatten writes shared tensors as copies, so no tied-tensor header overlap. Header holds only
  F16/F32 (+ints), so `mx.load` / transformers read it. Fixed in `convert_fp16.py`: `format=pt` metadata was missing when
  the input had none; tensors are now ordered widest-first so each starts aligned (odd-sized F16 before F32 tensors
  misaligned them); `rename` -> `replace` (fails on Windows when the output exists). Test: `tests/test_convert_fp16.py`.
  Consequence: reconverting an existing file no longer gives the pinned hash (order + metadata); published files and
  card hashes are unchanged, only new conversions use the new layout. mlx is not installable here: checked by header.
- Fallbacks: float16 copy missing / failed download / bad hash -> logged, float32 file (`test_fp16_weights.py`);
  offline never fetches the copy; sizes and SHA-256 are verified for every file (stamp cache for repeats).
- 2026-12-08 — `dev/v0.4.1`: parallel CPU suite: `FF_WORKERS=4 review/cpu_tests.sh <worktree> <unit> [args]` runs pytest-xdist (`-n 4 --dist loadgroup`, still one 20 GB unit and one CPU slot, OMP/MKL threads 16/N); `tests/conftest.py` puts every ref block of a `LOAD_ONCE` module in one `xdist_group` (each model loads once) and every other module in one group per module; `FF_DESELECT_FILE=<file of node ids>` skips tests that already passed in an earlier run. Measured with the slow tests: 15 240 tests (8711 passed, 6529 skipped, 2 failed) in 30 min 26 s on 4 workers vs about 1.5 h serial (and the serial run had only reached 12 % in that time); worker RSS up to 5.6 GB, cgroup anon about 11-12 GB of the 20 GB cap, no OOM. The run came after a stopped serial run: its 3987 passed/skipped tests (7b465ee84) were deselected, not rerun; later changes (e826585d7 test-only, xdist/conftest/script, nlf grid_sample) cannot affect them except via the conftest hook. Failures: nlf `F.grid_sample` now uses the shared sampler (lint test); gem-x-body@1 golden file in `golden/` is the CPU self-reference from d117dc1fb while `golden.toml` has the sha of the NVIDIA-code golden (merge ec8459c32): needs regenerating from NVIDIA's code, open.

## GPU suite runner (2026-12-08, kept passes 2027-01-01)

`review/gpu_suite.sh <worktree> <name> [--dry-run] [--only <regex>] [paths]` runs the `-m gpu --slow` tests of a worktree
with `tools/gpu_suite.py` as one systemd unit (MemoryMax 20G, TMPDIR on the SSD). Before a release it runs without options on
the final commit; after a stop or a crash the same command continues.

- **Only what has not passed yet.** A pass is stored with a digest of what the test used (`tools/test_results.py`): the
  modules its process had loaded, the data files of their packages (weights, references and kernel binaries are pinned there by
  SHA-256), GPU, driver, Python and package versions. While the digest is the same the pass counts (`KEPT` in the log). A change
  in one family reruns that family, one in shared code every model that uses it, a new PyTorch or driver everything. 3 % of
  the kept passes, drawn at random, run again each time; if one fails, every test runs. Skipped tests are never stored, and no
  pass is stored if the worktree is edited during the run. `--fresh` ignores the store.
- **One load for two checks.** `test_fp16_identity` compares the float16 copies with the run `test_golden.test_gpu` has just
  made of the float32 file, and converts a file once for both modes. Alone it still loads the model itself.
- **Two processes** for tests that are neither timed nor of a very big model (weights over 4 GB); the rest runs alone. What fails
  next to another test runs once more alone (`DIFF-PASSED`).
- **Blocks of the GPU lock:** units start for about 27 min per lock, then other jobs get a turn.

## Fused Swin MLP kernel (2026-12-09)

`fastforks.kernels.swin_mlp` runs a Swin block's MLP half (LayerNorm, fc1, GELU, fc2, residual) in one in-place
kernel (mma.sync, fc1 output kept in registers, no [tokens, 2C] hidden tensor); `shared/swin_sr/fused_mlp.py`
(`attach` / `residual_mlp_`) is the one entry point for SwinIR, HAT (HAB), DRCT and Swin2SR (post-norm) kernels runners.
Widths C 144 / 180 / 240 (pre-norm) and 180 (post-norm); other widths, fp32 weights, tanh GELU and strided tokens take
the module calls. fc2 sums 4 chunks in fp16 per fp32 add: full fp16 sums were 1-2 % faster but less accurate than the
unfused path, fp32 mma 13 % slower. Kernels mode: SwinIR / Swin2SR -16..-19 %, HAT -9..-11 %, DRCT -2 % (its dense
growth blocks are 212-308 wide, no kernel), peak reserved down up to 34 %; error equal or lower
(results/kopt_2026-12-09/swin_mlp.md). Portable unchanged. Local-only binaries until the release upload: `swin_mlp`.

## One cuDNN fp16-accumulate conv override (2026-12-09)

25 model files had their own `Conv2d` override around `cudnn_hacc.conv_half_acc` (`_hacc_conv` / `_hacc_forward`)
and 6 of them the same router (`_hacc_convs`, md5-identical; lingbot_map and resplat imported theirs from vggt /
depthsplat). They are now `cudnn_hacc.module_conv` (bias added after the conv), `module_conv_fused_bias` (bias in
cuDNN's conv + bias plan) and `route_convs(module)` (every fp16 groups-1, dilation-1, zero-numeric-padding conv,
weight channels-last). Each family keeps the bias variant it measured as faster; the
input cast `x.half()` is a no-op for fp16. Bit-identical: the kernels-mode goldens of all 27 affected families pass unchanged,
`test_route_convs_runs_the_plain_convs_as_module_conv` checks the helpers against the old direct call. Left as they
are: restormer (fuses only 1x1), film ("same" padding), gimm_vfi (reflect padding), metric3d's router (LoRA convs
with `r == 0`), `_optimize/fold.py` (BN-fold workstream).

## Wider Swin MLP kernels, HAT OCAB, bias in the conv plan (2026-12-09)

`swin_mlp` now also covers DRCT's dense growth widths 212 / 244 / 276 / 308 (padded to 224 / 256 / 288 / 320, warps
8 / 6 / 5 / 4 to fit 99 KB of shared memory). From C 224 up the A rows are reloaded from shared memory per k step
(`AREG` false) instead of held in registers: it frees registers (C 240 3.74 -> 3.61 ms; C 192 keeps registers, 2.22
vs 2.35); C 320 sums fc2 in fp32 (the fp16 sums spill). Per width vs the unfused MLP: 1.10-1.81x, 547-794 -> 109-159
MB. HAT's OCAB (the overlapping cross-attention block) runs its MLP half on the same kernel; `residual_mlp_`'s
fallback no longer calls `drop_path`, which OCAB lacks. Kernels mode: DRCT -5.1 / -5.3 %, HAT -1.8 / -2.0 %,
SwinIR-L -1.4 % (peak alloc DRCT +10 / +19 MB of padded weights, reserved HAT -78 MB). The bias in cuDNN's conv plan
was A/B-measured for every `module_conv` family (A1 / B / A2): faster for all 8 `route_convs` families (anysplat,
mvsplat, megaflow, vggt, lingbot-map -0.8..-2.5 %; depthsplat, recover, resplat already fused), so `route_convs`
always fuses; geocalib was 3.8 % faster but moved its focal length 0.2 % (golden fails; fixed below), nafnet mixed, span / dat /
realesr-general no gain: they keep the bias after the conv. results/kopt_2026-12-09/swin_mlp_wide.md.
`cudnn_hacc.module_deconv` (transposed conv, bias after) replaces the identical `_hacc_deconv` of RIFE and EMA-VFI and
the MiDaS-BEiT / ZoeDepth branch; gfpgan's `_hacc_module` is `module_conv_fused_bias` (goldens unchanged).

GeoCalib's golden failure with the bias in the plan was not a bug in the fused path but cuDNN's engine choice: for
channel counts off the multiple of 8 (its 64 -> 1 1x1 heads, the 3 -> 64 3x3 stem) the heuristic's first conv + bias
engine (39 resp. 11) sums in plain fp16 and is slower than the plain plan's engine (64 -> 1 at 320 x 480: mean error
0.0101 vs 0.0082, 0.117 vs 0.062 ms; 3 -> 64: 0.0056 vs 0.0036, 0.305 vs 0.141 ms); aligned shapes are bit-identical
or equally accurate across the engines. `CudnnHalfConv.conv` now fuses only when both channel counts are multiples of
8 (the rest add the bias after the conv), which holds for every family (`test_bias_not_fused_for_channels_off_the_multiple_of_8`).
GeoCalib now uses `module_conv_fused_bias`: golden passes (focal 873.41 as before), 30.6 -> 29.0 ms at 1080 x 1920
(graph replayed, 2 A/B rounds), memory and first call unchanged; the other fused families' goldens and speed are
unchanged (vggt, anysplat, mvsplat, megaflow, lingbot within 0.4 %). Note for A/Bs: rows of refs with an admitted
CUDA graph (`_measured_graphs`) must be measured on the profiles' host runtime (OMP_NUM_THREADS=4, one torch thread,
native allocator: `results/kgap2/graphenv`), else the graph is not admitted (geocalib ~51 ms eager vs 29 ms).
results/kopt_2026-12-09/geocalib/.

HAT-S (C 144) went from 12 warps with the A rows in registers to 16 warps reloading them (exactly 99 KB): 1.46 -> 1.39 ms per MLP at 270400 rows, hat-s-x4 517.3 -> 516.8 ms.

## Pre-folded float16 copies (2026-12-09)

`dev/v0.4.2-fold`: `tools/fp16_autokeep.py --fold` stores the BatchNorm folds both modes make through
`shared/bn_fold.fold_conv_bn` in the weight file (folded conv / linear weight and bias, BatchNorm tensors left out,
metadata `fastforks_folded_bn` + `fastforks_folded_from`); the checkpoint reader puts back stand-ins (gamma 1, var 1,
mean -0.0) whose runtime fold is a no-op (`bn_fold.stand_in`), so a file is never folded twice and old files load as
before. Each file is accepted only if every served tensor is bit-identical to the unfolded file in portable and
kernels mode (tensors only `FastModel.original` holds are not compared: that module is not run). 20 refs fold:
hgnetv2 b2-b6 -50 % vs float32 (hosted b4 66.9 -> 39.6 MB), dfine s/m/l/x -27..-42 %, efficientvit_b2 -50 %,
efficientformer l1/l3/l7 -27..-32 %, efficientvit-sam l0-xl0 -19..-31 %; the 9 hosted copies 845 -> 695 MB and 8 refs
newly pass the 15 % bar. 34/34 GPU goldens pass with the folded files (output max |diff| 0 vs the original), speed
and peak memory unchanged (6 refs, both modes). Not uploaded: files, sha256 and actions in
`results/fp16_fold/manifest.jsonl` (README there). The tool also makes the unfolded float16 copy and keeps
the smaller one (`choice` in the manifest): folding can lose where an fp16-exact conv must stay float32. The torch
`fuse_conv_bn_eval` / `fuse_conv_bn_weights` users and the LiteMLA kernels fold now go through the shared core
(bit-identical). Follow-up: memfof, sea-raft (its kernels `conv_bn`), las2 and timm's ConvNorm `fuse` (repvit, shvit)
fold through the core in both modes (`bn_scale_shift` no longer aliases a float32 beta: memfof's folds had failed);
repvit (9 refs, -16..-24 %) and shvit (4, -41..-47 %) pass the 15 % bar (13 new files, 420 MB), las2 ~1 %, memfof and
sea-raft (autocast) < 0.3 %; goldens 102/102, verify 26/26 max |diff| 0, runtime speed and peak memory unchanged.
coatnet_rmlp_2 has no portable fold; its kernels "+83 MB over portable" is the relative-position bias cache
(138.6 MB, both modes) measured against a portable floor row from before the cache (now kernels 406 < portable 435 MB).

## ViT classifiers: cuBLAS token GEMMs in graph replays (2026-12-09)

Why the plain ViTs gained nothing from kernels mode: at classifier sizes (197 tokens x batch 1-8) their time is the
token GEMMs, and in GPU time our fused CUTLASS linear (bias + activation epilogue) is 5-30 % slower than cuBLAS below
about 800 rows (`results/kopt_2026-12-09/vit/gemm_bench.jsonl`, all ViT-B / L widths); eagerly the fused kernel still
wins on launch count, in a CUDA graph replay launches are free. `graph_sized()` (cuBLAS for token GEMMs up to
`LIN_GRAPH_ROWS`) was used only by `libnet.features`; the classifier runner (`libnet._torch.Kernels`) now enters it for
every small call admitted for graphs, eager or captured, so replays and the eager first call agree. A/B (kernels,
graph runtime, 2 rounds, batch 1 224 px): deit / vit_base augreg2 / falconsai 1.72 -> 1.47 ms (-15 %), swin_base 2.23
-> 2.10 (-6 %), dinov2_vitl14_lc 5.03 -> 4.89 (-3 %), CNN / hybrid classifiers unchanged (+-0.8 %, efficientvit_b2
1.175 -> 1.184 within its floor); peak alloc +3-5 MB, reserved and first call unchanged. A threshold change for the
eager path (fused vs cuBLAS by rows x width) gained 0.35 % in the fit and was not made. Goldens pass in the default and
the graph runtime. `results/kopt_2026-12-09/vit/`. Superseded in v0.5.1: the narrower tiles of `_gemm.tile` fill the
GPU at those sizes, so `graph_sized` and `LIN_GRAPH_ROWS` are gone.

## IGEV kernels blocks shared (2026-12-09)

The 7 IGEV-derived stereo families (igev_stereo, selective_igev, igev_plusplus, great_igev, monster, monster_plusplus,
mocha_stereo) each carried copies of the same kernels-path blocks (BasicConv / BasicConv_IN / ResidualBlock forwards,
the strip-wise context stem, GeoLookup, the ConvGRU, context preparation, motion encoder, update block; ~1160 lines).
They now live once in `shared/cnn_kernels/igev.py` (same licence and source as `cnn_kernels`: our IGEV fork's
cuda-kernels branch), with the variant that drifted ahead kept: the ConvGRU with the fused fill parts and a non-fused
fallback (selective_igev's copy lacked the fill path; MonSter's was its batch-1 path, identical there). The families
keep their forward, their own update block where it differs (igev_plusplus, selective_igev, monster's warp-bound
heads) and their strip size. `test_kernels_blocks_are_shared_not_copied` AST-hashes every top-level def of >= 5 lines
in the families' kernels code and fails on a new identical copy outside a short documented allowlist. All 27 GPU
goldens of the 7 families pass (kernels); speed unchanged (`results/kopt_2026-12-09/dedup/`).

## OCR: pinned device-to-host reads (2026-12-09)

`_core.upload.to_host(*tensors)`: the reverse of `to_device`, CUDA tensors copied into pinned buffers asynchronously
and waited for once (a pageable copy of a full-image map costs ~1 ms more and every `.cpu()` syncs on its own). Used
by the OCR detection post-processing (probability map, component rows) and the CTC decode; `_core.instances` too.
A/B (kernels, 2 rounds, medians): ppocrv5-server 85.56 -> 85.36 ms, v5-mobile 34.09 -> 33.79, v6-medium 70.94 -> 70.61,
v6-small 32.63 -> 32.00, v6-tiny 17.93 -> 17.63 (0.2-1.9 %); peak alloc unchanged, first call unchanged. Goldens pass;
`test_to_host_matches_cpu`. `results/kopt_2026-12-09/ocr/`.

## Grounding DINO: bi-attention as two SDPA calls (2026-12-09)

The fusion layer's vision<->text bi-attention materialised the [heads, 13k vision, text] weights in both directions
(plus the max-subtract, clamps and a transpose copy). It is now two `scaled_dot_product_attention` calls on the same
projections (padding masks negated to SDPA's polarity), for all 4 Grounding-DINO-style families (one override of the
HF / MM bi-attention modules). A/B (2 rounds, medians, old -> new): grounding-dino-tiny 800x1344 kernels 80.4 -> 72.1 ms
(-10 %), portable 103.5 -> 95.0 (-8 %), peak alloc 987 -> 865 MB; grounding-dino-base kernels 102.7 -> 94.4 (-8 %),
1105 -> 1009 MB; llmdet-large kernels 343.3 -> 308.3 (-10 %), portable 450.8 -> 415.4, 2484 -> 1996 MB; reserved
-120..-900 MB; first call unchanged. Precision: score p99 against the fp32 golden is fp16 rounding noise (0.013-0.041
across equivalent fp16 orderings); mm-grounding-dino-tiny kernels moved 0.0161 -> 0.0287 (bound 0.025) while its
portable and mm-gdino-base kernels improved. SDPA in fp32 (0.0135) costs 30-45 % (text side only: +25 %, and worse,
0.041), so kernels mode of that ref got a documented score bound 0.032 (`gpu_extra_kernels`). All 16 gdino goldens
pass. `results/kopt_2026-12-09/gdino/`.

## SAM prompt nets and other shared code no longer copied (2026-12-09)

The SAM prompt encoder / two-way transformer / mask decoder / common blocks were vendored 3x (sam, sam_hq,
efficientvit_sam) next to `shared.sam_prompt.net`, which holds the identical files; the families import the shared
ones (header notes the import). Also unified onto the shared copy: SAM pre-processing and mask decoding
(`shared.sam_prompt`), window partition / one-hot keys / attention (`shared.sam_attention`, also cellpose_sam), the
CLIP tokenizer (sam3, torch + MLX), RAFT's engine constant `S` (raft_stereo, sea_raft kernels), CSPNeXt `ConvAct`
(rtmo), and the Sapiens2 ViT backbone (sapiens2_normal imports it from sapiens2 segmentation, a shared `Vit` arch
dataclass; params stay torch-free). ~620 lines less. `test_family_code_does_not_copy_shared_code` fails on a family
file equal to a `shared/` file (>= 10 lines) or a top-level def of >= 5 lines equal to a shared def (outside vendored
`net/` dirs; one MLX allowlist entry). Goldens of all touched families pass (kernels + portable), outputs unchanged.
`results/kopt_2026-12-09/dedup2/`.

## RIFE kernels: `ema_warp` warps and side-major block inputs tried, not kept (2026-12-09)

Profile (rife-4.25 kernels 1080p, eager): of 18.7 ms GPU, the float32 `grid_sample` warps take 3.3 ms (full
resolution 2 x 1.0 ms + frame 0.6), the grids' `addcdiv` 0.7, the block input's channels-last copy 0.7 and the slice
copies into it ~1 ms. Tried: (a) the full-resolution warps on `ema_warp` (same bilinear border align-corners
sample): its float32 7-channel path is slower than `grid_sample` (0.8 ms per side, also with channels-last sources);
(b) channels-last block inputs: the 1-4 channel slice writes become strided (+2.2 ms with upstream's channel order);
(c) side-major inputs (conv0 weights permuted) with the full-resolution warp written straight into the channels-last
fp16 input: -94 MB peak, but 19.5 vs 18.8 ms (the warp kernel and the timestep / flow / mask slice writes). Kept as
is; a dedicated warp-into-block-input kernel (both sides, all 28 channels in one pass) would be the next step.
`results/kopt_2026-12-09/rife/` (ab.sh, prof_k.py).

## Drifted near-duplicates across families unified (2026-12-09)

Identical-AST scan of top-level defs across families (`results/kopt_2026-12-09/dedup3/scan.py`), each copy moved onto
the better variant with a general test; outputs bit-identical unless noted.
- ViT position table: VGGT, Pi3, AnySplat, MegaFlow, DINOv2, UniDepth V2, UniK3D overrode `FastViT.interpolate_pos`
  for DINOv2's offset-0 rule (bicubic by size); `fast_vit.pos_table` covers both offsets (`test_fast_vit_pos`: exact
  vs both upstream variants; only TIPSv2's bilinear rule may override).
- MonSter++ kernels: its 240-line copy of MonSter's forward / prepare (six identical blocks) is now MonSter's,
  parametrized by the IGEV++ GWC volume and the family's own `net` modules. A/B 6 cases max |diff| 0; speed
  (kernels, 3 refs x 2 sizes, new/old/new/old) equal or faster (MonSter++ large 634.5 vs 639.4 ms), peak equal.
- SAM prompt frame: `shared.sam_prompt.scale_prompts` / `postprocess_masks` replace 4 copies (SAM, SAM-HQ,
  MobileSAM, EfficientViT-SAM); exact vs upstream `ResizeLongestSide` / `postprocess_masks` (`test_sam_prompt_scale`).
- SAM-HQ encoders: `sam_hq/fused.py` (a copy of SAM's fused encoder) and its portable `encode` deleted; SAM's
  `FusedEncoder(early=True)` / `fast.encode_early` also return the first global block's output
  (`test_sam_hq_encoder`: vs upstream HQ `ImageEncoderViT`).
- MoCha: its `_motion_encoder` copy -> `shared.cnn_kernels.igev.motion_encoder_fast`.
- Video frames: tracking / matting / promptable video `_frame` copies -> `core.Model._frame` (`keep_uint8` for SAM
  2-style uint8 runners; `test_video_frame`).
- RoPE q/k affine: `_swap_index` / `_swap` / rotate in VGGT, Pi3, AnySplat, MegaFlow -> `shared.qk_affine.rope_swap`
  / `qk_rotate` (VGGT's compile-safe index; `test_qk_affine` vs rotate-half RoPE2D).
- Splat quaternions: `matrix_quaternion` / `quaternion_product` (DepthSplat, MVSplat; ReSplat imported DepthSplat's)
  -> `multiview/_runner.py`; `test_family_code_does_not_copy_shared_code` now also scans `_core/` and task-level
  `*/_*.py` modules.
Goldens (kernels + portable) of all touched families pass (98 golden tests). Kept as a copy: bridgedepth / nmrf `_swap`
(`_KERNELS_COPIES`, documented there).
`results/kopt_2026-12-09/dedup3/`.

## Stereo regression tail and bilinear weight matrices shared (2026-12-09)

Drift cleanup, second round (each onto the better variant, general test).
- Stereo eval tail: the three row-chunked "trilinear upsample -> softmax -> regression" copies (GwcNet, PSMNet,
  CasGwcNet `regress.py`) -> `stereo/_regress.upsample_softmax_regress(cost, values: int | Tensor, ...)`. Index and
  per-pixel hypotheses bit-identical (GPU, fp16 + fp32, fused and chunked); CasGwcNet stage 1 (uniform `[1, D, 1, 1]`
  hypotheses) now takes the GEMV branch PSMNet / GwcNet used instead of `sum(p * values)`: max |diff| 9.2e-5 px
  (rel 4.8e-7), tail 12.98 -> 11.24 ms at 544x960, extra peak equal (164.8 MiB). `test_chunked_tail_matches_the_full_upsample`
  (factors x block heights x index / uniform / per-pixel vs one full upsample); 10 goldens pass.
- Bilinear weight matrices: StableNormal / Marigold normals `_bilinear_weights`, OMNI-DC MLX `bilinear_matrix`,
  GeoCalib host `_bilinear_matrix` (float64), `mlx_bilinear._taps` and `mlx_resize.linear_taps_aligned` ->
  `torch_cpu_np.linear_matrix` / `linear_taps(align_corners=)` with torch's single-rounding source index: every entry
  equals torch's weight bit for bit (225 size pairs: the float32 copies differed in 112, the float64 one in 156/160,
  `test_linear_matrix_holds_torchs_bilinear_weights`). GeoCalib's host numerics move to torch's; goldens of the four
  families pass. `mlx_resize`'s two double-rounding `_fma` (one shadowed the other) -> `torch_cpu_np.fma32`: antialias
  and bicubic tap tables unchanged on 81 size pairs (`fma_check.py`).
- RAFT-style flow pieces: the convex upsampling (RAFT, SEA-RAFT, FlowSeek, ReCoVER) and SEA-RAFT's bilinear
  correlation pyramid + window lookup (SEA-RAFT, FlowSeek) -> `flow/_raft.py`, FlowSeek's variant (no unused halving
  after the last level); same ops otherwise. `test_flow_raft_ops` (vs the direct definitions); 34 goldens pass.
`results/kopt_2026-12-09/dedup4/`.

## First-call outliers: cuDNN plan building (2026-12-09)

cProfile of the cold first call (1080x1920): PP-OCRv6 tiny portable 2.58 s, of which 2.06 s in 231 `torch.conv2d`
calls (9 ms each; second call 42 ms), GeoCalib portable 1.89 s, 1.33 s in 306 convs; kernels mode 0.18 s (its own conv
paths). The cost is cuDNN's per-shape heuristics / plan build plus lazy kernel loading (benchmark mode is off), so
the portable path keeps it (upstream pays the same); no change.
`results/kopt_2026-12-09/survey2/fc/`.

## MoGe / LingBot-Depth view-plane uv tables built per call (2026-12-09)

Survey of peak-memory outliers: MoGe-2 ViT-S kernels peaked above portable (710 vs 530 MiB allocated at 994x1482). The
largest owner between calls was the cached per-size view-plane uv tables of the neck (108 MiB, fp16 NHWC per level),
and the neck's level convs wrote their outputs into new maps next to them. The tables are now built on the device
per call (`bias + u * w_u + v * w_v`, one broadcast write per level) and the neck's convs write in place into the
table they add, as the heads already did; LingBot-Depth (same neck) shares the change and keeps only its position
tables cached. Kernels mode, 994x1482, before -> after: MoGe-2 ViT-S 26.78 -> 28.00 ms, peak 710 -> 495 MiB
allocated (768 -> 588 reserved), first call at a new size 0.113 -> 0.028 s; ViT-L 70.5 -> 71.4 ms, 1310 -> 1086 MiB;
MoGe-3 ViT-L 139.1 -> 140.7 ms, 1416 -> 1304 MiB; LingBot-Depth 159.5 -> 160.4 ms, 1236 -> 1124 MiB. The build costs
0.9 ms of GPU time (PyTorch's broadcast add runs at ~140 GB/s; a split fp16 GEMM, a flat 2-D `addcmul` and fp16 parts
were not faster or not closer to the fp32 reference); all rows stay under the speed floor (`speed_check check`: 0
regressions); kernels goldens of MoGe-2 S/B/L, MoGe-3 and LingBot-Depth pass. Tables differ from the old CPU `addmm` in
<= 1 fp16 ulp (8.8k of 37M values). Results: results/kopt_2026-12-09/survey2/mem/ (persist_owner, peak_owner,
uv_before/uv_after.jsonl, uv_build_bench).

## Integration check of the merged dev/v0.4.2 head (2026-12-09)

Both agents' changes on dev/v0.4.2 (kernels work and the BN-fold work) checked together at 7ccec06b2: the CPU side
(`select_tests.py main HEAD` families plus the repo-wide rule tests) found two rule-test failures, fixed in 546792cb5
(GPU lock taken from `--lock` / `FF_GPU_LOCK`, missing `mlx` marks); the GPU goldens of the families both agents touched
(373 ids, chunks of 40 under the GPU lock) gave 371 passed, 2 skipped (nlf-l: its golden file is not in the golden store),
0 failed. Later commits (shared stereo tail, flow ops, MoGe uv tables) ran their own family goldens. Results:
results/kopt_2026-12-09/integ/.

## Lint debt to zero outside the BN-fold files (2026-12-09)

`uv run --frozen ruff check` / `ruff format --check` (ruff 0.17.2, the CI commands) are clean on dev/v0.4.2 except the files the BN-fold workstream edits (`tests/test_bn_fold_core.py` 44, `tools/fold_core/measure.py` 39, `tools/fp16_autokeep.py` 13, `_optimize/blocks.py` 8, `tools/fp16_audit.py` 5 + format, `_optimize/fold.py` 2 + format, `tools/convert_fp16.py` 1) and `review/run_scripts/padreport.py` (22 + format). `torch.inference_mode` is an allowed boolean-positional call in pyproject (FBT003; positional because dynamo rejects `mode=`), so the per-site noqas went away; modules that import torch lazily keep a reasoned noqa (ruff cannot resolve the name there). `tools/gpu_suite.py`: docstrings, `TIMEOUT_RC` / `MAX_STALLS` constants, `main` split into `split_serial` / `run_suite`, the dead `serial` argument of `make_units` (both branches of its `min` term were `10**6`) removed, `git rev-parse` without a shell; `make_units` and `load_times` give identical results to the old file (synthetic ids, three release_1208 suite logs). `tools/speed_check.py`: the chunked float comparison of `trt_output_diagnostics` is its own `_float_diff`, the unused `args` of `_file_inputs` dropped. The rest are line wraps, docstring summaries, two test imports moved to the top, one unused import. No behaviour change; 3153 passed, 124 skipped on the touched modules' tests plus the rule tests.
results/kopt_2026-12-09/lint/

## Metric3D kernels decode: drop dead intermediates before the final upsampling (2026-12-09)
The kernels-mode Metric3D ViT-L per-call peak was +106 MiB over portable (peak trace: at `upsample_flow` the encoder token maps, the raw and gated context, and the fused GRU state buffers were still referenced by `_decode` locals). `_decode` now deletes them once read; no numeric change (both goldens pass). Per-call peak over the built model at 518x770: kernels 447 -> 307 MiB (portable 341); speed_check peak_alloc 1248 -> 1100 MB, reserved 1372 -> 1186 MB at the same speed (91.0 ms vs floor 90.0, within noise; `check` 0 regressions). Also: the ruff listing on origin/dev/v0.4.1 (not pushed there).
results/kopt_2026-12-09/vitmem/ (m3d_after.txt, m3d_golden.txt, m3d_speed.jsonl), results/kopt_2026-12-09/lint/v041_ruff.txt

## Profile of popular kernels families; load-time outliers; speed_check flags un-admitted graph pins (2026-12-09)

A kernels speed_check with profiles of ten popular families (grounding-dino-tiny, birefnet, sam3, depth-pro,
realesrgan-x4plus, loftr-outdoor, sam2.1-hiera-large, depth-anything-v2-l, gmflow regrefine6, big-lama) found them
GPU-bound and within their floors except big-lama (28.1 vs 19.7 ms). That was the measuring host, not the code: its
CUDA graph pin admits replay only on the profiles' host runtime (OMP_NUM_THREADS=4, one torch thread, native
allocator); speed_check's default env runs it eagerly. On that runtime it measures 19.87 ms, peak alloc 219 MB (floor
19.71 ms / 219 MB). speed_check now marks such rows (`graph_host: mismatch`, from the new
`linux_graph_defaults.host_runtime`, which `allows` uses too) and `check` names the cause on a regression; a test
checks every profile is a host runtime plus resources. The 2026-12-07 kernels `load_s` outliers (da3-giant 109 s,
sapiens2-pose-1b 40 s) are page-cache / HDD-blob artifacts: 5.1 / 1.9 s cold / warm for da3, 1.4 s warm for sapiens2,
warm kernels load equal to portable; no code change, re-measure in the final pass.
results/kopt_2026-12-09/prof3/, results/kopt_2026-12-09/startup/.

## Kernels-above-portable memory outliers re-measured: stale floors, graph pools (2026-12-09)

Screen of the floor for kernels rows whose peak allocation exceeds portable by > 10 % and 30 MB, re-measured now:
Marigold V2 518x770 kernels 792 MB = portable (floor 882; per-stage probe: encode / DiT / decode peaks equal, the
DiT 581 vs 619 MiB lower in kernels); MoGe-2 and Metric3D were fixed earlier today; clipseg (374 vs 330) and
mobile-sam (203 vs 171) are their admitted CUDA graph pools: on the pins' host runtime 2.77 / 6.94-7.28 ms at the
floor memory, 0 regressions, while speed_check's default env runs them eagerly (4.4 / 9.1-9.3 ms, now flagged
`graph_host: mismatch`). coatnet_rmlp_2 (+83 MB) is a BN-fold site, left to its owner.
results/kopt_2026-12-09/marimem/.

## Integration check after the lint / Metric3D / speed_check batch (2026-12-09)

The lint commit's source changes are comments, docstrings, line wraps and `lru_cache(maxsize=None)` -> `cache` (no
behaviour change; one wrapped retinaface line restored to a readable comment); Metric3D ran its goldens, the graph
admission refactor its unit tests and the big-lama graph replay on the pins' runtime (19.87 ms). Repo-wide rule tests
plus graph / speed-floor tests: 3088 passed, 67 skipped. No GPU golden rerun needed for this batch.
results/kopt_2026-12-09/integ/.

## CUDA graph pins on default host settings: threads and OMP do not matter (2026-12-09)

Why the pins require OMP_NUM_THREADS=4, one torch thread and the native allocator: the policy admits a graph only on
the exact host runtime its receipt was measured on (`tools/graph_profile.py` pins one torch thread; the receipts record
the env), i.e. timing validity, not correctness; the allocator also selects a different capture path
(`_native_or_pooled`). Measured 8 pinned families (clipseg, big-lama, mobile-sam, geocalib, retinaface, rtmo-s,
resnet50, d-fine-s; raft-small 375x1242 unpinned as control), kernels mode, graph on vs off, in 7 host runtimes: the
pins', torch defaults (OMP unset, 8 threads), each of OMP / threads / expandable_segments changed alone, and
cudaMallocAsync. Outputs are bitwise identical to eager in every case; the graph speed-up is the same in all native
runtimes (clipseg 4.41 -> 2.78, big-lama 28.3 -> 19.9, geocalib 51.5 -> 29.0, d-fine-s 8.78 -> 2.43, rtmo-s 5.59 ->
2.83 ms on defaults), cumulative time to request 15 is lower in every runtime, and expandable_segments changes
neither speed nor parity (reserved a few MB either way; d-fine-s +20 MB in speed_check). cudaMallocAsync: same parity and speed-up but +150..400 MB
reserved with graphs. So only the allocator matters (for memory); OMP and the torch thread count do not. Policy
unchanged here; proposal (diff, numbers, risks) on branch dev/v0.4.2-graph-defaults: graphhost/proposal.txt there.
results/kopt_2026-12-09/graphhost/ (table.txt).

## `mode="auto"` kept 17 fast-kernel models on portable: stale fixed-size cells (2026-12-09)

A default user (`load(ref)`, default torch threads and allocator, fp16) of dfine-s-coco got portable at 11.5 ms while
kernels run 8.7 ms eager (2.44 ms with the pinned graph). auto_portable.json takes the median of portable/kernels over
the fixed-size table of docs/benchmarks.md plus the speed rows; the 2026-12-04 fixed-size cells (kernels about equal to
portable, older kernels code) outvoted the current speed rows. All 32 listed models re-measured with tools/bench_sizes.py
(default env, `--fresh mode`, 480x640 + 1080x1920; segformer-b0 all four sizes) and the cells replaced: kernels are
1.28-1.41x faster for the 16 dfine/deim/rtdetrv4 models (first call 393 vs 886 ms for dfine-s), 1.20x for
cotracker3-offline, segformer-b0-ade20k 1.13-7.4x with a quarter of the memory (12 MP 8.3 ms / 462 MiB vs 61.8 ms /
2232 MiB), u2net, u2net-human-seg and rf-detr-seg-s 1.05-1.06x; regenerated, 15 models stay portable (lw-detr, rf-detr
det/keypoint, geocalib, anycalib, lvface-t, u2netp, the ViT taggers: 0.97-1.04x eager on defaults), also on Windows.
results/kopt_2026-12-09/userfirst/ (modes_table.txt, sizes.jsonl; rows.jsonl: first-call/new-size probe of 20 popular refs).

## First call under default settings: CUDA context next to the torch import (2026-12-09)

The 250-400 ms first calls (rtmo-s, rtdetrv2/dfine, birefnet) are lazy CUDA module loading of torch op translation units (10-43 ms each: pow, vector_norm, topk, flip, addcmul, ...), cuDNN's depthwise fp16 start-up (~150 ms) and cuFFT (~130 ms); cudnn.benchmark is off, so no autotune, and the steady state starts with the second call. big-lama's 279 ms at a new size did not reproduce (66-69 ms vs 64 steady). The load warm-up only started after the torch import inside `load` (~0.9 s when torch was not imported first) and spent its first ~250 ms on the context. `warmup.prime` now creates the CUDA primary context through the driver in a thread next to that import (torch's runtime reuses it; a load that resolves elsewhere releases it): loads 0.12-0.21 s shorter on 10 models, first call, steady speed and peaks unchanged; nothing changes when torch is imported before `load`. Extending/reordering the warm-up steps (depthwise conv, reductions first) cut first calls by 50-300 ms but lengthened loads by more (driver contention), so it was dropped. `mode="auto"` on a fresh default env picks kernels for segformer-b0-ade20k, cotracker3-offline, u2net and rtdetrv4-s-coco and portable for lw-detr-small-coco, as auto_portable.json says.
Results: `results/kopt_2026-12-09/firstcall/summary.txt`

## Code quality: shared per-family duplicates (2026-12-09)
Unified copied per-model code onto one version each, behaviour unchanged: the SAM 2 / SAM 3 pinned host-copy ring and `to_device` moved to `shared/host_copies.py`; TIPSv2 reuses the DINOv2 runners through `network` / `fast_vit` hooks instead of a copied ViT runner; the seven IGEV-derived Apple `MetalKernels` share an `IgevMetal` mixin in `stereo/_runner.py`; CodeFormer and GFPGAN (torch + MLX) share `restoration._runner.aligned_face`. About -330 lines net. Targeted CPU tests, the MRO check and the GPU goldens of all touched families passed; tipsv2-b14 / dinov2-vitb14 kernels stay at the floor (1.56 ms, same peak memory).
Results: results/kopt_2026-12-09/dedup/

## Gap survey; YOLOX / RTMDet kernels load without the fp32 network copy (2026-12-09)
Survey of the speed floor for detection, segmentation, depth and matting under default settings (kernels): speed outliers are matanyone (kernels 0.94 of portable), Video Depth Anything (0.88, temporal head) and the Grounding DINO family (0.80); the clearest gap was memory: the YOLOX and RTMDet kernels runners reserved 1.5-2.2x the portable memory and more than upstream fp32 (yolox-m 228 vs 112 / 160 MB). A probe showed 160 MB in the default pool for 52 MB of weights: `optimize(copy.deepcopy(self.net.float()))` held two fp32 copies at load (228 MB peak) and fragmented the pool; the two graph pools (net + canvas) add 46 + 22 MB. The runners now optimize the network in place (the portable copy was dropped anyway): peak reserved -12 to -106 MB on all 12 refs (yolox-m 228 -> 176, rtmdet-x 396 -> 300), load 0.78 -> 0.55 s (yolox-m), 1.72 -> 0.96 s (rtmdet-m), speed unchanged (within 2 %); goldens 24 passed, floor rows updated. Sharing one graph pool between the canvas and network caches (~22 MB more) needs cross-cache stream ordering in GraphCache and is left open.
Results: results/kopt_2026-12-09/gaps/

## Speed outliers VDA / MatAnyone were stale rows (2026-12-09)
The gap survey's slowest kernels-vs-portable ratios came from old rows, not from the current code. Video Depth Anything (s and metric-s, archived TUM 88-frame harness): 480x640 kernels 479 ms / 1646 MB vs portable 935 ms / 1888 MB (0.51; old row 835 ms), 1080x1920 737 ms / 3952 MB vs 1389 ms / 4526 MB (old 1233 ms / 6486 MB); profile split encoder 221 ms, temporal head 248 ms. The 8 video rows are replaced in docs/data/speed.jsonl. MatAnyone 1080x1920 (speed_check): kernels 602 ms / 1600 MB reserved vs portable 845 ms / 2712 MB (0.71; old rows 911 vs 966 ms from 2026-11-19), rows exported. Grounding DINO / LLMDet were worked on earlier today (results/kopt_2026-12-09/gdino). The VDA 32x994x1482 and 40x480x640 rows (other harness) are still the old ones.
Results: results/kopt_2026-12-09/outliers/

## RTMPose / RTMW / DWPose / RTMO kernels load without the fp32 network copy (2026-12-09)
Grep of all families for the YOLOX/RTMDet pattern (deepcopy of the network before `optimize` at load): the remaining real cases were RTMPose-family `Kernels` (deepcopy of the backbone+neck trunk) and RTMO (deepcopy of the backbone and of each head map); the other hits are intentional (tiny Grounding DINO head, ShuffleNet build, RTMO's neck copy for `_Fuse`, InSID3's fp32 SVD backbone). Both now optimize in place; RTMPose moves the trunk to the CPU first so the fp32 device weights are freed whole (in place on the device left holes that cost dwpose-t +18 MB reserved; `FASTFORKS_ARENA=1` left no hole either, but only because it turns the CUDA graph pins off; see the arena entry below). 32 pose refs, kernels, speed_check `--check`: 0 regressions, speed equal or up to 7 % faster, peak reserved down up to 78 MB (rtmw-x-384 614 -> 536, dwpose-l-384 440 -> 362, rtmpose-l-halpe26-384 438 -> 370), load time down up to 0.57 s (dwpose-l-384 1.24 -> 0.67 s, rtmw-x 1.91 -> 1.53 s); goldens 64 passed. Floor rows re-exported.
Results: results/kopt_2026-12-09/loadcopy/

## Stale floor rows re-measured; VDA clip rows replaced (2026-12-09)
Scan of the floor (`results/kopt_2026-12-09/stale_scan.txt`): 12 of 868 kernels/portable pairs above 0.9, plus old-protocol stereo rows. 15 refs re-measured with speed_check in both modes (40 rows, exported). Real gains the old rows hid: lvface-t/s/b/l kernels 3.4/3.4/5.9/6.5 -> 0.71/1.13/1.74/2.55 ms, nmrf-sceneflow kernels 51.5 -> 44.5 ms (375x1242) and 195.6 -> 164.2 ms (994x1482), aliked-flexglue kernels 128.6 -> 111.5 ms with 2178 -> 896 MB reserved, mlsd 7.7 -> 6.7 ms. Stereo rows from 2026-12-07 matched within 1 %. Ten rows showed more reserved memory than their floor. For wd-vit-tagger-v3, xfeat-lighterglue, nmrf-sceneflow and the VDA portable clip, the old row's own commit, run through the same probe, gives the same or more memory as HEAD. Those floors came from other harnesses or allocator runs, not from code changes. The other cases: mlsd allocates +7 MB since 0.3.0 (the same release made it 8 % faster), and since 0.4.0 it reserves +16 MB at equal allocation, an allocator segment layout change (the edges code was only refactored); lvface-l kernels' +36 MB is its graph pool (2.5x faster). V-JEPA 2's 64-frame `64x256x256` rows were being timed by speed_check as one 256x256 image (16 ms vs 796 ms). `jobs()` now skips `FxHxW` labels outside multi-view, with a test. The VDA clip rows were redone on the current code (`vda_clip.py`, speed_check protocol), s and metric-s. 40x480x640: kernels 375.8 -> 219.3 ms / 1282 MB, portable 448.2 ms / 1444 MB. 32x994x1482 with the clip on the GPU: kernels 364 -> 221.4 ms / 1358 MB, portable 469 ms / 2340 MB. 32x994x1482 decoded CPU clip to CPU depth, the scope paired with the upstream rows: kernels 628 -> 354.5 ms / 1316 MB, portable 823 -> 619.4 ms / 2180 MB. Old src gives 2180 MB too, so the old 1666 MB came from the other harness.
Results: results/kopt_2026-12-09/stale/

## `FASTFORKS_ARENA=1`: its memory saving is the missing CUDA graph pool (2026-12-09)
`linux_graph_defaults.allows()` refuses every graph pin when `FASTFORKS_ARENA=1`. `arena.compact` also skips networks under 64 MB, so dwpose-t is not compacted at all. A/B on dwpose-t, convnext_large, dfine-x-coco and dinov2-vitl14 (kernels, 2 rounds) compared three runs: off, arena on, and arena on with the pins allowed. Arena on: 1.92 -> 2.70 ms, 3.05 -> 4.40 ms, 6.81 -> 13.5 ms and 4.69 -> 5.30 ms, with 2-28 MB less reserved. Arena on with the pins allowed is identical to off in speed and memory: 144 / 478 / 278 / 680 MB. So after the in-place loads, compaction saves nothing on these families. The lower reserved memory comes only from running eagerly, which is also the cause of the slowdown. There is no cheap fix that keeps one without the other, so the code is unchanged. The earlier note that the arena fixed dwpose-t's hole is corrected in the pose entry above.
Results: results/kopt_2026-12-09/arena/

## Flow: SEA-RAFT modules and the pixel grid shared in `flow/_raft.py`; stale Metal imports fixed (2026-12-10)
Second duplicate sweep (exact-AST scan of `src`, `dups.txt`). SEA-RAFT and FlowSeek carried identical copies of the encoder and update block, ReCoVER of the ConvNeXt block, and five flow families a pixel grid with equal values. `ResNetFPN`, `BasicBlock`, `ConvNextBlock`, `BasicMotionEncoder` and `BasicUpdateBlock` (with the `dim, num_blocks, corr_channels` signature) and `coords_grid` now live in `flow/_raft.py`; SEA-RAFT, FlowSeek, ReCoVER, RAFT, MegaFlow and MemFlow import them, with the same module tree and state-dict keys (164 lines fewer in `src`). The scan also found that SEA-RAFT's Metal forward imported `_coords` / `_upsample` from its net, which the 2026-12-09 `flow/_raft.py` move had removed (an ImportError on MPS kernels; dev/v0.4.2 only), and two GPU / MPS tests that called the removed private helpers. Fixed, plus a general policy test: every relative import in `kernels/` and `mlx*.py` code, the paths the Linux CI cannot run, must name something its module defines (0.5 s; it flags the old Metal import). Not unified: the MLX copies (MLX cannot run here), the IGEV `Portable` glue and the restoration `_network` four-liners, which bind each family's own skeleton. Today's shared helpers are used everywhere they apply: `HostCopies` (SAM 2 / SAM 3; SAM 2's flags and MatAnyone's pinned output are different patterns), `IgevMetal` (all 7 IGEV-derived families), `aligned_face` (CodeFormer, GFPGAN). Targeted CPU tests 3076 passed; goldens sea-raft 14, flowseek 6, recover 6, raft 22, megaflow 2, memflow 6 passed; flow GPU unit tests and `test_raft_flow` fuzz passed. A pure move, so no speed run.
Results: results/kopt_2026-12-10/dedup5/

## SAM 3.1 evaluated: plan only (2026-12-10)
The SAM 3.1 weights are local (`data/gated_models/sam3.1`, the native 3.5 GB checkpoint only, no transformers file), and our pinned sam3 commit already contains the release. The image detector has SAM 3's architecture with retrained tensors: a value-matched key map from the native layout to ours covers 1466 of 1468 keys, so an image variant needs only a load-time converter. The video tracker is a new multiplex architecture (457 new keys, about 4800 lines upstream) and is not a weight swap for our `video`. Not implemented: the image variant only pays off if an image eval shows a gain over SAM 3, and the tracker port is a 1-2 week block of its own. Plan in `docs/plans/sam3.1.md`.
Results: results/kopt_2026-12-10/sam31/

## SAM 3.1 image variant `sam3.1` (2026-12-10)
`sam3.1` runs SAM 3's detector with SAM 3.1's weights, read from Meta's native `sam3.1_multiplex.pt` (gated, local only) by a load-time key converter (`sam3/native.py`: renames, fused QKV split into views, tracker necks dropped); SAM 3's own `sam3.pt` converts tensor for tensor to its transformers file (`tests/test_sam3_native.py`). Golden `sam3.1@1` recorded and checked on CPU and GPU. Parity against the native upstream repo (bf16 autocast) on 40 COCO text and 16 box prompts: symmetric mask IoU 0.992 / 0.997 kernels, 0.992 / 0.993 portable (sam3 vs its upstream: 0.996 / 0.989). COCO val2017 (every 10th image, text prompts): box / mask mAP 52.39 / 45.05 kernels, 52.43 / 45.08 portable vs sam3 52.83 / 45.14, so SAM 3.1 brings no image gain. Speed equals sam3 (same network): 98.8 ms kernels, 168.2 ms portable at 1024², peak 1868 / 1822 MiB allocated; floor rows added. The multiplex video tracker is the next stage; `video` with `sam3.1` raises until then.
Results: results/kopt_2026-12-10/sam31/
