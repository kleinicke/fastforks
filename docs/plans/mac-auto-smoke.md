# Mac `mode="auto"` smoke sweep (2026-12-02)

Default call (`task.load(name)` then `model(image)`, no device or mode) on Apple silicon, so `auto` takes the MLX
port (fp16). Input: a 320x240 crop of `test_data/depth_scene/l_00_img.png` (a second shifted crop for pairs). First
call = load excluded, MLX export/compile included. Warm = best of calls 2 and 3. MPS = `FASTFORKS_MLX=0`,
`device="mps"` (PyTorch MPS, the route `auto` replaces). All outputs finite, torch tensors, no errors.

| model | family | auto first (ms) | auto warm (ms) | MPS first (ms) | MPS warm (ms) | warm auto/MPS | note |
|---|---|---|---|---|---|---|---|
| depth-anything-v2-s | depth | 136 | 60 | 745 | 78 | 0.77 | |
| moge-2-vits-normal | depth | 715 | 289 | 555 | 302 | 0.96 | |
| segformer-b0-ade20k | segmentation | 1241 | 20 | 343 | 33 | 0.61 | |
| rtdetrv2-s-coco | detection | 873 | 38 | 362 | 42 | 0.90 | |
| owlv2-b16 | detection (open vocab) | 665 | 283 | 831 | 394 | 0.72 | no boxes above the default threshold on this photo, boxes with `score_threshold=0` |
| realesrgan-x4plus | restoration | 2530 | 585 | 733 | 624 | 0.94 | 2.5 s first call |
| nafnet-gopro | restoration | 1819 | 58 | 512 | 122 | 0.48 | |
| aliked-lightglue | matching | 4553 | 86 | 1387 | 238 | 0.36 | 4.5 s first call |
| raft-small | flow | 564 | 35 | 1116 | 34 | 1.03 | MPS uses Metal kernels |
| rtmpose-m | pose | 2546 | 9 | 445 | 16 | 0.56 | 2.5 s first call |
| siglip2-b16-256-text | image_text | 454 | 36 | 56 | 37 | 0.97 | weights were not cached: 1.4 GB downloaded to the cache on /Volumes/Daten |
| igev-stereo-sceneflow | stereo | 2452 | 293 | 2688 | 308 | 0.95 | returned NumPy, see bug 1 |
| sam-vit-b | promptable seg | 711 | 342 | 1010 | 576 | 0.59 | |
| rife-4.25 | interpolation | 611 | 10 | 221 | 19 | 0.53 | |
| birefnet-lite | matting | 4144 | 343 | 1138 | 433 | 0.79 | 4.1 s first call |

No model is slower than MPS warm by more than 2x (worst: raft-small at 1.03, MPS there runs Metal kernels).
The first call is the cost: MLX is 3 to 6x slower than MPS on the first call for nafnet, rtmpose-m, realesrgan,
birefnet-lite, aliked-lightglue and segformer (1.2 to 4.5 s), then faster warm.

## Bugs

1. Fixed: on `auto` (and `device="mlx"`) stereo returned NumPy `disparity` / `confidence` although the docs and
   README say tensors, and `outputs="torch"` was ignored. `Model._finish` now converts the NumPy views of an array
   runner's plain call to tensors (`stereo.calibrated.host_views_to_torch`; on MPS stand-in: tensors on `mps`).
   `outputs="numpy"` and calibrated / `run_many` results are unchanged. Test: `test_stereo_host_views_become_tensors`.

## Left

- First-call latency of the MLX route (above) is by design; `FASTFORKS_MLX_PLAN_CACHE` helps repeat processes.
- The sweep ran `auto` and `mps` in one process, so the first MLX row also pays Metal's shader compile. Fresh-process
  rechecks: rtmpose-m first call 1493 ms in the first process, 570 ms in the next (Metal's on-disk shader cache);
  segformer-b0 599 / 580 ms. The 2.5 s numbers above are first-ever runs.
  Same recheck, second-run first calls: aliked-lightglue 972 ms (MPS 1387), birefnet-lite 1283 (MPS 1138),
  realesrgan-x4plus 1306 (MPS 733). So only the very first run on a machine is slow; later processes are within about
  2x of MPS on the first call and ahead of it warm.

## Round 2 (2026-12-02): other families and API variants

Same method (320x240 crop, one fresh process per model and mode, `FASTFORKS_OFFLINE=1`, only cached weights; MPS =
`FASTFORKS_MLX=0`, `device="mps"`). First call = load excluded; warm = best of calls 2 and 3. Backend is MLX
(fp16) unless noted.

| model | family | auto first (ms) | auto warm (ms) | MPS first (ms) | MPS warm (ms) | warm auto/MPS | note |
|---|---|---|---|---|---|---|---|
| convnext_tiny.fb_in1k | classification | 521 | 14 | 388 | 14 | 1.00 | |
| resnet50.tv2_in1k | classification | 314 | 9 | 136 | 11 | 0.82 | |
| hed | edges | 1911 | 63 | 335 | 61 | 1.03 | |
| pidinet | edges | 2245 | 74 | 678 | 82 | 0.90 | |
| ppocrv5-mobile | ocr | 10537 | 18 | 1753 | 31 | 0.58 | 10.5 s first call (many text-box shapes compile) |
| parseq-tiny | ocr | 1170 | 37 | 459 | 38 | 0.97 | `auto` stays on MPS; `device="mlx"`: 1409 / 11 ms (3.4x faster warm) |
| geocalib-pinhole | calibration | 580 | 487 | 1013 | 259 | 1.88 | closest to the 2x line; new shapes recompile (2 to 3 s) |
| cotracker3-offline | tracking | 4624 | 146 | 694 | 132 | 1.11 | 4.6 s first call |
| tapir | tracking | 1632 | 63 | 1368 | 59 | 1.07 | |
| video-depth-anything-s | depth (video) | 1663 | 370 | 1496 | 705 | 0.52 | |
| stablenormal-turbo | normals | 9065 | 1570 | 2405 | 1787 | 0.88 | 9 s first call |
| sapiens2-normal-0.4b | normals | 7728 | 6088 | 1983 | 1795 | 3.39 | `auto` runs on the CPU, see "Left" |
| u2net | matting | 978 | 52 | 603 | 79 | 0.66 | |
| inspyrenet | matting | 9054 | 624 | 1496 | 589 | 1.06 | 9 s first call |
| vitmatte-s | matting (trimap) | 633 | 21 | 1117 | 32 | 0.66 | |
| big-lama | inpainting | 629 | 77 | 809 | 84 | 0.92 | |
| gfpgan-v1.4 | face restoration | 3772 | 118 | 388 | 142 | 0.83 | |
| swinir-m-x4 | super-resolution | 2340 | 1002 | 1572 | 1155 | 0.87 | |
| mask2former-swinl-ade20k | segmentation | 2884 | 425 | 1225 | 589 | 0.72 | |
| bisenet-face-parsing | segmentation | 1159 | 13 | 393 | 14 | 0.93 | |
| grounding-dino-tiny | detection (open vocab) | 1649 | 256 | 1855 | 614 | 0.42 | |
| dfine-s-coco | detection | 7356 | 29 | 594 | 34 | 0.85 | 7.4 s first call |
| yolox-s | detection | 816 | 34 | 824 | 24 | 1.42 | backend `kernels` (conv_mlx) |
| dinov2-vits14 | features | 69 | 15 | 208 | 16 | 0.94 | |

Not run: `stereo.from_photos` (two shifted crops of one photo is not a camera move: the clean `InputError` "the
epipole lies in or near the photo" is raised on `auto` and MPS alike), multiview and volume models (not cached or
too heavy for the shared Mac). No weights were downloaded.

API variants on `auto` for every model above (outputs and errors checked against the docs): `outputs="numpy"`
(NumPy, same shapes), grayscale and RGBA PNG, a list of two images and a `[2, H, W, 3]` NumPy batch (batched
tensors, or a list of results for detection / OCR), 257x131 and 32x32 inputs (correct shapes, or the documented
`InputError` for models with a minimum size such as gfpgan's 512 px), 2000x1500 for the models that are quick
(correct shapes; swinir x4 -> 6000x8000 took 40 s), no NaN or inf anywhere. A new input shape recompiles on MLX
(0.1 to 3 s, up to 3 s for geocalib and video-depth-anything). `device="mlx"` explicitly (parseq-tiny, convnext_tiny,
u2net, hed, dfine-s, cotracker3, sapiens2-normal) gives the same backend, types and numbers as `auto` where `auto`
already takes MLX.

### Bugs fixed

2. `device="cpu"` default on a Mac for a family without validated MPS dtypes (sapiens2 normals, sapiens2 seg / pose,
   marigold-v2, zipdepth, vjepa2, mediapipe, edgetam, seedvr2) made `mode="auto"` try its CUDA kernel libraries on
   the CPU: `load("sapiens2-normal-0.4b")` raised `FileNotFoundError: .../kernels/sapiens2_ops/manifest.toml`.
   `_no_auto_kernels` now skips kernels on anything but CUDA or MPS. Test: `test_auto_skips_kernels_on_the_cpu`.
3. Calibration (and any array runner with 0-d maps) on MLX: `roll`, `pitch`, `vfov` of a single image were NumPy
   scalars, not 0-d tensors (batches were right; MPS was right). `unbatch` keeps 0-d arrays, so `_finish` converts
   them. Test: `test_unbatch_keeps_zero_dim_numpy_arrays`.

### Left

- The same ten families (above) default to the CPU on a Mac, so `auto` never reaches their MLX ports: sapiens2-normal
  `auto` 6.1 s warm vs 1.7 s with `device="mlx"` and 1.8 s on MPS (3.4x slower than MPS). Fixing it means choosing a
  default device or route per family (measured entries in apple_mlx.json), a policy decision.
- `parseq-tiny` `auto` stays on PyTorch MPS (no auto route in apple_mlx.json) although `device="mlx"` is 3.4x faster
  warm (11 vs 37 ms).
- First calls: ppocrv5 (10.5 s), inspyrenet (9 s), stablenormal-turbo (9 s), dfine-s (7.4 s), cotracker3 (4.6 s)
  are first-ever-run numbers in this sweep (Metal shader compile included), by design as in round 1.
- geocalib-pinhole warm is 1.9x MPS (487 vs 259 ms), under the 2x line; yolox-s 1.4x (34 vs 24 ms).

### Follow-up (2026-12-02): families without MPS now default to MLX float32, not the CPU

The ten families that default to the CPU on a Mac (no validated MPS dtype) never reached their MLX port with `auto`:
sapiens2-normal ran 6.1 s warm on the CPU against 1.7 s on MLX. `load_variant` now routes `mode="auto"` with no device
on Apple silicon to the family's MLX port in float32 when `apple_mlx.json` has no measured route (`_mlx_for_mps(...,
cpu_default=True)`); results stay on the CPU as before, and a failing port falls back to the CPU load. sapiens2-normal:
6939 ms to 1688 ms warm.

## Round 3 (2026-12-02): retrieval, calibration, multiview, volume, flow, matching, tracking, interpolation, features, SAM variants

Same method as round 2 (`FASTFORKS_OFFLINE=1`, cached weights only, one fresh process per model, default `load(name)`
with no device or mode, 3 calls, warm = best of calls 2 and 3). Inputs: 320x240 crops of
`test_data/depth_scene/l_00_img.png` (shifted by 6 px steps for pairs, 8 shifted frames and two query points for
trackers, 3 views for multiview, a 96^3 synthetic CT-like volume at 3 mm for volume, a point prompt for SAM).
MPS warm = `FASTFORKS_MLX=0` (only measured for the slower models). Backend `mlx` = MLX port, `result.*` on `mps`.
All outputs are torch tensors on `mps` (cpu for vjepa2), finite, no warnings printed, no float64 errors except bug 4.

| model | task | backend | auto first (ms) | auto warm (ms) | MPS warm (ms) | status |
|---|---|---|---|---|---|---|
| boq-dinov2 | retrieval | mlx fp16 | 257 | 35 | | ok, descriptor [12288] |
| lvface-t | retrieval | mps fp32 | 450 | 7 | | ok, [512]; stays on MPS (no MLX route) |
| megaloc | retrieval | mlx fp16 | 128 | 34 | | ok, [8448] |
| anycalib-pinhole | calibration | mlx fp16 | 1145 | 517 | 280 | ok, `vfov` 0-d tensor; 1.85x MPS warm |
| patchmatchnet | multiview | mlx fp16 | 1205 | 11 | | ok with float32 cameras; FAIL with float64, bug 4 |
| mvsplat-re10k | multiview | mlx fp16 | 3858 | 196 | | ok with float32 cameras; FAIL with float64, bug 4 |
| depthsplat-small-re10k | multiview | mlx fp16 | 1954 | 198 | | ok with float32 cameras; FAIL with float64, bug 4 |
| resplat-small-dl3dv | multiview | mlx fp16 | 6602 | 757 | | ok with float32 cameras; FAIL with float64, bug 4 |
| totalsegmentator-total-3mm | volume | mlx fp16 | 2030 | 527 | 593 | ok, labels [96,96,96] uint8 |
| nnfoundation-cnn | volume | mlx fp16 | 928 | 219 | | ok, 6 feature maps |
| nninteractive | volume | mlx fp16 | 4725 | 1915 | 4081 | ok, bool mask |
| raft-large | flow | mlx fp16 | 369 | 61 | | ok |
| raft-large-kitti | flow | mlx fp16 | 109 | 61 | | ok |
| gmflow-scale2-mixdata | flow | mlx fp16 | 910 | 68 | | ok |
| memflow | flow | mlx fp16 | 4090 | 134 | | ok, 4 s first call |
| memfof | flow | mlx fp16 | 763 | 117 | | ok at 256x256; 240x320 raises the documented `InputError` (min 256 px) |
| neuflow-v2 | flow | mlx fp16 | 1886 | 20 | | ok |
| sea-raft-s | flow | mlx fp16 | 311 | 39 | | ok |
| flowformer-small-things | flow | mlx fp16 | 1774 | 163 | | ok |
| flowseek-t | flow | mlx fp16 | 1470 | 128 | | ok |
| waft-a1 | flow | mlx fp16 | 2888 | 153 | | ok |
| recover-rn | flow | mlx fp16 | 365 | 30 | | ok |
| stabilize (neuflow-v2), 12 frames | flow | mlx fp16 | 3010 | 262 | | ok; frames uint8 and path float64 are on the CPU |
| xfeat | matching | mlx fp32 | 1748 | 9 | | ok, 1.2k keypoints |
| xfeat-lighterglue | matching | mlx fp32 | 611 | 27 | | ok |
| disk-lightglue | matching | mlx fp16 | 687 | 299 | 1944 | ok |
| loftr-indoor | matching | mlx fp16 | 4600 | 450 | 676 | ok, 4.6 s first call |
| dedode-v2-b | matching | mlx fp16 | 2064 | 1238 | 1454 | ok |
| loma-b64 | matching | mlx fp16 | 1597 | 745 | 923 | ok |
| romav2 | matching (dense) | kernels (mlx) fp16 | 3584 | 3287 | 3776 | ok, warp [2,H,W] + certainty |
| alltracker-tiny | tracking | mlx fp16 | 2362 | 592 | 1168 | ok, tracks [8,2,2] |
| locotrack-s | tracking | mlx fp16 | 3178 | 75 | | ok |
| bootstapir | tracking | mlx fp16 | 1933 | 170 | | ok |
| cotracker3-online | tracking | mlx fp16 | 3574 | 253 | | ok |
| track-on-r | tracking | mlx fp16 | 3033 | 722 | 1968 | ok |
| tapnext | tracking | mlx fp16 | 2578 | 1011 | 1498 | ok |
| film | interpolation | mlx fp16 | 1529 | 129 | | ok |
| ema-vfi-small | interpolation | mlx fp16 | 2325 | 21 | | ok |
| gimm-vfi-r | interpolation | mlx fp16 | 2990 | 362 | 1016 | ok |
| rife-4.26 | interpolation | mlx fp16 | 654 | 12 | | ok |
| dinov3-vits16 | features | mlx fp16 | 153 | 8 | | ok |
| dinov3-convnext-tiny | features | mlx fp16 | 223 | 9 | | ok |
| pe-core-t16-384 | features | mlx fp16 | 176 | 6 | | ok |
| clip-b16-openai | features | mlx fp16 | 76 | 20 | | ok |
| c-radio-v3-b | features | mlx fp16 | 85 | 20 | | ok |
| tipsv2-b14 | features | mlx fp16 | 91 | 25 | | ok |
| siglip2-b16-256 | features | mlx fp16 | 64 | 20 | | ok |
| vjepa2-vitl-fpc64-256 | features | mlx fp32 | 154 | 72 | | ok, outputs on the CPU (no-MPS family, as in the round 2 follow-up) |
| mobile-sam | promptable seg | mlx fp16 | 1165 | 58 | | ok |
| sam2.1-hiera-tiny | promptable seg | mlx fp16 | 159 | 117 | | ok |
| efficientvit-sam-l0 | promptable seg | mlx fp32 | 126 | 46 | | ok |

No model is slower than MPS warm by more than 2x (worst: anycalib-pinhole 1.85x). Not run (heavy, > 2 GB weights on the
shared Mac): vggt-1b, vggt-omega, pi3, lingbot-map, mapanything, anysplat, mvsanywhere, megaflow, c-radio-v3-g/h,
dinov2-vitg14, sam-hq-vit-h, sam3. `triposr` and `track-on2` were not cached. No weights were downloaded.

### Bugs

4. Open: multiview on the MLX route with `cam_to_world` passed as float64 (documented: float64 stays float64, on the CPU
   for MPS) fails in `Model._finish`, for every calibrated multiview model (patchmatchnet, mvsplat, depthsplat, resplat):

   ```
   File ".../_core/model.py", line 556, in _move_result
     return result if device is None else cast("_Result", _results_to(result, torch.device(str(device))))
   File ".../_core/model.py", line 301, in _results_to    return out.to(device)
   File ".../_core/outputs.py", line 108, in to           return self._converted("torch", device)
   File ".../_core/outputs.py", line 119, in <lambda>     ... t.to(device)
   TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64.
   ```

   Same call with `FASTFORKS_MLX=0` (PyTorch MPS) works and returns `cam_to_world` float64 on the CPU. Float32 cameras
   work on MLX. Repro: `/tmp/ff3/mv2.py patchmatchnet float64`. Suspected cause: `_results_to` / `Outputs._moved`
   moves every tensor of the MLX result to `mps`, including the float64 `cam_to_world` that the MPS path keeps on the
   CPU (`multiview/_api.py` line 444 logic is not mirrored in the MLX `_move_result`).

Minor, not bugs: the first call of memflow / loftr / nninteractive / resplat / mvsplat is 3.9 to 6.6 s (Metal shader
compile on a first-ever run); `lvface-t` stays on PyTorch MPS with no MLX route (7 ms warm, fine).
